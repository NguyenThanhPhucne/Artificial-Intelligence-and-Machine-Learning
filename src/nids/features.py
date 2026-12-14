"""Feature selection and the base preprocessing pipeline shared by every model.

Every transformation that learns from data (dropping constant columns, scaling, SMOTE)
sits inside an imbalanced-learn Pipeline. Cross-validation then refits these steps on
each training fold only, so no statistic from a validation fold or the test set can
leak into the model.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config


def model_columns(
    X: pd.DataFrame, include_dst_port: bool = False
) -> tuple[list[str], list[str]]:
    """Return the (categorical, numeric) column lists that models may see.

    Timestamp is always dropped. Dst Port is dropped in the main model because CIC
    created the labels from the attack schedule, IPs, ports and protocol, so the port
    encodes the labelling procedure rather than traffic behaviour;
    `include_dst_port=True` exists only for the ablation that measures this.

    Parameters
    ----------
    X : pd.DataFrame
        Feature frame.
    include_dst_port : bool
        Keep Dst Port among the numeric columns.

    Returns
    -------
    tuple[list[str], list[str]]
        Categorical columns, then numeric columns, in frame order.
    """
    excluded = set(config.MODEL_EXCLUDED_COLS)
    if include_dst_port:
        excluded.discard(config.DST_PORT_COL)
    categorical = [c for c in config.CATEGORICAL_COLS if c in X.columns]
    numeric = [c for c in X.columns if c not in excluded and c not in categorical]
    return categorical, numeric


def timing_columns(columns) -> list[str]:
    """Return the columns matching ``config.TIMING_COL_PATTERN``, in input order.

    Parameters
    ----------
    columns : Iterable[str]
        Column names to filter.

    Returns
    -------
    list[str]
        Timing column names.
    """
    pattern = re.compile(config.TIMING_COL_PATTERN)
    return [c for c in columns if pattern.search(c)]


def shape_columns(X: pd.DataFrame) -> list[str]:
    """Return Protocol plus every numeric model column that is not a timing column.

    Two flows with equal values in all of these columns sent the same packets with the
    same sizes, headers, flags and windows; they differ only in when the packets
    arrived.

    Parameters
    ----------
    X : pd.DataFrame
        Feature frame; a Label column, if present, is ignored.

    Returns
    -------
    list[str]
        Categorical columns followed by the non-timing numeric columns.
    """
    categorical, numeric = model_columns(
        X.drop(columns=[config.LABEL_COL], errors="ignore")
    )
    timing = set(timing_columns(numeric))
    return categorical + [
        c for c in numeric if c not in timing and pd.api.types.is_numeric_dtype(X[c])
    ]


def symlog(values: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
    """Apply sign(x) * log1p(|x|).

    Plain log1p fails on the window columns, which contain -1 ("no TCP window") and
    give -infinity. The transform is monotonic, keeps 0 at 0, and compresses the heavy
    right tails of byte counts and microsecond durations so that variances and
    correlations are not dominated by a few extreme flows.

    Parameters
    ----------
    values : pd.DataFrame or np.ndarray
        Numeric input.

    Returns
    -------
    pd.DataFrame or np.ndarray
        Transformed values, same type and shape as the input.
    """
    return np.sign(values) * np.log1p(np.abs(values))


def symlog_transformer() -> FunctionTransformer:
    """Return `symlog` as a pipeline step that keeps feature names.

    Returns
    -------
    FunctionTransformer
        Unfitted transformer with one-to-one feature names.
    """
    return FunctionTransformer(symlog, feature_names_out="one-to-one")


class CorrelationFilter(TransformerMixin, BaseEstimator):
    """Drop numeric columns that are strongly rank-correlated with a kept column.

    Two columns with a high correlation carry largely the same information, which
    makes linear coefficients unstable and costs fitting time. Spearman's rank
    correlation is used rather than Pearson's because most strong relationships
    between flow features are monotonic but curved, which Pearson under-states; ranks
    are also unchanged by the optional symlog step, so the same columns are chosen
    with or without it.

    The scan is greedy in input order: a column is kept when its |rho| with every
    column kept so far is below `threshold`. The rule is learned in `fit` only, so
    inside a cross-validated pipeline each training fold chooses its own columns and
    the validation fold never influences the choice.

    Parameters
    ----------
    threshold : float
        |rho| at or above which a column counts as redundant.
    """

    def __init__(self, threshold: float = 0.7) -> None:
        self.threshold = threshold

    def fit(self, X, y=None) -> CorrelationFilter:
        frame = self._as_frame(X)
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        # Pearson correlation of the ranks is Spearman's rho; NaN (constant column) = 0.
        rho = frame.rank().corr().abs().fillna(0.0).to_numpy()
        names = list(frame.columns)
        kept: list[int] = []
        dropped: dict[str, str] = {}
        for j in range(len(names)):
            partner = next((k for k in kept if rho[j, k] >= self.threshold), None)
            if partner is None:
                kept.append(j)
            else:
                dropped[names[j]] = names[partner]
        self.n_features_in_ = len(names)
        self.kept_indices_ = np.array(kept, dtype=int)
        self.kept_columns_ = [names[k] for k in kept]
        self.dropped_ = dropped
        return self

    def transform(self, X):
        if hasattr(X, "iloc"):
            return X.iloc[:, self.kept_indices_]
        return np.asarray(X)[:, self.kept_indices_]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)[self.kept_indices_]
        return np.asarray(self.kept_columns_, dtype=object)

    @staticmethod
    def _as_frame(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        array = np.asarray(X, dtype=float)
        return pd.DataFrame(array, columns=[f"x{i}" for i in range(array.shape[1])])


def build_preprocessor(
    X: pd.DataFrame, include_dst_port: bool = False
) -> ColumnTransformer:
    """Build the unfitted column transformer: one-hot Protocol, drop constants, scale.

    * Protocol (0, 6, 17) is a category, not a quantity, so it is one-hot encoded;
      `handle_unknown` ignores an unseen protocol at prediction time instead of failing.
    * VarianceThreshold(0) removes the columns that are constant in the training fold.
      Ten columns are constant in the whole file, but the pipeline finds them on each
      fold rather than from a hard-coded list, which stays correct if the data changes.
    * StandardScaler puts features on comparable scales. Logistic Regression and SMOTE
      (which interpolates between nearest neighbours by Euclidean distance) both need
      this; tree models are scale-invariant, so the step is harmless for them and
      keeps one pipeline for all.

    Parameters
    ----------
    X : pd.DataFrame
        Feature frame that fixes the column lists.
    include_dst_port : bool
        Keep Dst Port among the numeric columns.

    Returns
    -------
    ColumnTransformer
        Unfitted transformer producing named output columns.
    """
    categorical, numeric = model_columns(X, include_dst_port)
    # A plain scikit-learn Pipeline is enough here; the imblearn Pipeline is only needed
    # at the outer level, where the resampler sits. The "log" step is a pass-through by
    # default; the hyper-parameter search may switch it to symlog, because heavy right
    # tails can dominate a linear model even after standardisation (trees are
    # unaffected by monotonic maps).
    numeric_steps = SkPipeline(
        [
            ("log", "passthrough"),
            ("drop_constant", VarianceThreshold(threshold=0.0)),
            # Off by default; the feature-selection ablation sets a CorrelationFilter.
            ("corr_filter", "passthrough"),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            (
                "protocol",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
            ("numeric", numeric_steps, numeric),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(
    X: pd.DataFrame,
    estimator: BaseEstimator,
    sampler: BaseEstimator | None = None,
    include_dst_port: bool = False,
) -> Pipeline:
    """Assemble preprocessing, an optional resampler (SMOTE) and an estimator.

    The resampler sits after scaling and inside the imblearn Pipeline rather than
    resampling before cross-validation: imblearn applies samplers only during `fit`,
    so synthetic flows are created from each training fold alone and never appear in a
    validation fold or the test set. Resampling before the split would let synthetic
    copies of test-like flows into training and inflate every score.

    Parameters
    ----------
    X : pd.DataFrame
        Feature frame that fixes the column lists.
    estimator : BaseEstimator
        Final classifier.
    sampler : BaseEstimator or None
        Resampler placed between preprocessing and the model, if any.
    include_dst_port : bool
        Keep Dst Port among the numeric columns.

    Returns
    -------
    Pipeline
        Unfitted imblearn pipeline with steps preprocess, [resample], model.
    """
    preprocess = build_preprocessor(X, include_dst_port)
    steps: list[tuple[str, BaseEstimator]] = [("preprocess", preprocess)]
    if sampler is not None:
        steps.append(("resample", sampler))
    steps.append(("model", estimator))
    return Pipeline(steps)
