"""Exploratory analysis functions that operate on the training set only.

Every ranking here (variance, correlation, mutual information) is a statistic of the
data; computing it on the full sample would let test-set information shape feature and
model choices.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from . import config
from .features import model_columns, shape_columns, symlog


def numeric_model_features(X: pd.DataFrame) -> pd.DataFrame:
    """Return the non-constant numeric columns the main model can see.

    Timestamp, Dst Port and Protocol are excluded.
    """
    _, numeric = model_columns(X)
    numeric_frame = X[numeric]
    return numeric_frame.loc[:, numeric_frame.nunique() > 1]


def class_counts(y: pd.Series) -> pd.DataFrame:
    """Return the count and percentage of each class, sorted by class name."""
    counts = y.value_counts().sort_index()
    return pd.DataFrame({"flows": counts, "percent": counts / counts.sum() * 100})


def missing_values(X: pd.DataFrame) -> pd.Series:
    """Count missing values per column, keeping only columns that have any.

    Cleaning removes them earlier, so the result should be empty; it checks that
    cleaning happened.
    """
    counts = X.isnull().sum()
    return counts[counts > 0]


def descriptive_statistics(X_numeric: pd.DataFrame) -> pd.DataFrame:
    """Return summary statistics of every numeric feature on the raw scale.

    The mean sits far above the median wherever a few very long or large flows exist,
    which skewness quantifies. Kurtosis is excess kurtosis (0 for a normal
    distribution), pandas' convention.
    """
    q1, q3 = X_numeric.quantile(0.25), X_numeric.quantile(0.75)
    return pd.DataFrame(
        {
            "mean": X_numeric.mean(),
            "median": X_numeric.median(),
            "mode": X_numeric.mode().iloc[0],
            "std": X_numeric.std(),
            "variance": X_numeric.var(),
            "min": X_numeric.min(),
            "max": X_numeric.max(),
            "range": X_numeric.max() - X_numeric.min(),
            "IQR": q3 - q1,
            "skewness": X_numeric.skew(),
            "kurtosis": X_numeric.kurt(),
        }
    )


def variance_ranking(X_numeric: pd.DataFrame) -> pd.Series:
    """Rank features by variance after the symlog transform, highest first.

    On the raw scale the ranking would only reproduce the units (bytes per second and
    microseconds against flag counts); after symlog it reflects spread relative to
    each feature's own magnitude.
    """
    return symlog(X_numeric).var().sort_values(ascending=False)


def correlation_matrix(X_numeric: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Return the Pearson correlation of the symlog-transformed columns.

    A handful of very long flows would dominate Pearson's r on the raw scale.
    """
    return symlog(X_numeric[columns]).corr()


def highly_correlated_pairs(
    corr: pd.DataFrame, threshold: float = 0.95
) -> pd.DataFrame:
    """List each feature pair with |r| >= threshold once (upper triangle only)."""
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pairs = upper.stack().rename("r").reset_index()
    pairs.columns = ["feature_a", "feature_b", "r"]
    return pairs[pairs["r"].abs() >= threshold].sort_values(
        "r", key=np.abs, ascending=False
    )


def mutual_information_ranking(
    X_numeric: pd.DataFrame, y: pd.Series, seed: int = config.SEED
) -> pd.Series:
    """Rank features by mutual information with the class label, highest first.

    Unlike an ANOVA F-test, it does not assume roughly normal data, and it captures
    the non-linear, threshold-like separations of brute-force flows.

    Parameters
    ----------
    X_numeric : pd.DataFrame
        Numeric features.
    y : pd.Series
        Class labels.
    seed : int
        Random state of the estimator.

    Returns
    -------
    pd.Series
        Mutual information per feature, sorted descending.
    """
    scores = mutual_info_classif(X_numeric, y, random_state=seed)
    return pd.Series(scores, index=X_numeric.columns).sort_values(ascending=False)


def label_entropy(y: pd.Series) -> float:
    """Return the Shannon entropy H(Y) of the labels in nats.

    Mutual information with the label cannot exceed H(Y), so quoting it as a share of
    H(Y) shows how far a feature alone determines the class.
    """
    p = y.value_counts(normalize=True).to_numpy()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def select_diverse(
    ranking: pd.Series, X_numeric: pd.DataFrame, k: int = 6, max_abs_r: float = 0.9
) -> list[str]:
    """Pick the k best-ranked features, skipping any redundant with one already picked.

    A feature is kept only if its |r| (after symlog) with every kept feature is below
    `max_abs_r`; a raw top-k would show the same pattern several times (for example
    maximum and mean packet length).

    Parameters
    ----------
    ranking : pd.Series
        Scores indexed by feature name, best first.
    X_numeric : pd.DataFrame
        Numeric features.
    k : int
        Number of features to keep.
    max_abs_r : float
        Redundancy threshold on |r|.

    Returns
    -------
    list[str]
        Chosen feature names, in ranking order.
    """
    transformed = symlog(X_numeric[ranking.index])
    chosen: list[str] = []
    for feature in ranking.index:
        if all(
            abs(transformed[feature].corr(transformed[c])) < max_abs_r for c in chosen
        ):
            chosen.append(feature)
        if len(chosen) == k:
            break
    return chosen


def outlier_share(
    X_numeric: pd.DataFrame, y: pd.Series, columns: list[str]
) -> pd.DataFrame:
    """Return the % of flows outside Tukey's fences, per class.

    The fences (Q1 - 1.5 IQR, Q3 + 1.5 IQR) are computed within each class, because a
    value extreme for benign traffic can be typical for an attack.
    """
    rows = {}
    for label, group in X_numeric[columns].groupby(y, observed=True):
        q1, q3 = group.quantile(0.25), group.quantile(0.75)
        iqr = q3 - q1
        outside = (group < q1 - 1.5 * iqr) | (group > q3 + 1.5 * iqr)
        rows[label] = outside.mean() * 100
    return pd.DataFrame(rows)


def port_profile(X: pd.DataFrame, y: pd.Series, top: int = 3) -> pd.DataFrame:
    """Return each class's most frequent destination ports and their share."""
    frames = []
    for label, ports in X[config.DST_PORT_COL].groupby(y, observed=True):
        share = ports.value_counts(normalize=True).head(top) * 100
        frames.append(
            pd.DataFrame(
                {
                    "class": label,
                    "dst_port": share.index.astype(int),
                    "percent_of_class": share.to_numpy(),
                    "distinct_ports_in_class": ports.nunique(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


# --- Pearson versus Spearman ----------------------------------------------------------

CORRELATION_METHODS = ("pearson_raw", "pearson_symlog", "spearman")


def pairwise_correlations(X_numeric: pd.DataFrame) -> pd.DataFrame:
    """Return one row per pair of non-constant columns with three correlations.

    Pearson's r measures linear association and Spearman's rank correlation any
    monotonic one. Pearson after symlog is included to show whether symlog brings
    Pearson close to Spearman.
    """
    frame = X_numeric.loc[:, X_numeric.nunique() > 1].astype(float)
    matrices = {
        "pearson_raw": frame.corr(method="pearson"),
        "pearson_symlog": symlog(frame).corr(method="pearson"),
        "spearman": frame.corr(method="spearman"),
    }
    upper_i, upper_j = np.triu_indices(frame.shape[1], k=1)
    names = np.asarray(frame.columns, dtype=object)
    pairs = pd.DataFrame({"feature_a": names[upper_i], "feature_b": names[upper_j]})
    for method, matrix in matrices.items():
        pairs[method] = matrix.to_numpy()[upper_i, upper_j]
    return pairs


def correlation_method_counts(
    pairs: pd.DataFrame, thresholds: tuple[float, ...] = (0.7, 0.9, 0.95)
) -> pd.DataFrame:
    """Count the pairs whose |correlation| reaches each threshold, per measure.

    0.7 marks high correlation; 0.9 and 0.95 show how the picture changes for
    near-duplicate columns.
    """
    counts = {
        method: [int((pairs[method].abs() >= t).sum()) for t in thresholds]
        for method in CORRELATION_METHODS
    }
    return pd.DataFrame(counts, index=pd.Index(list(thresholds), name="threshold"))


# --- Subsample for a readable pair plot -----------------------------------------------


def stratified_subsample(
    X: pd.DataFrame,
    y: pd.Series,
    n: int,
    keep_all: str = "FTP-BruteForce",
    seed: int = config.SEED,
) -> tuple[pd.DataFrame, pd.Series]:
    """Draw `n` training rows for plotting, keeping every row of class `keep_all`.

    A plain random draw would keep almost no FTP flows (37 of 60,000); the rest of
    the sample is filled in proportion to the other classes.

    Parameters
    ----------
    X : pd.DataFrame
        Training features.
    y : pd.Series
        Class labels.
    n : int
        Total number of rows to draw.
    keep_all : str
        Class whose rows are all kept.
    seed : int
        Random state for the draw.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        Sampled features and labels, in original row order.
    """
    rare = y.index[y == keep_all]
    others = y.drop(index=rare)
    remaining = n - len(rare)
    shares = others.value_counts(normalize=True)
    quotas = (shares * remaining).round().astype(int)
    # Rounding can miss n by a few rows; the largest class absorbs the difference.
    quotas.iloc[0] += remaining - quotas.sum()
    rng = np.random.default_rng(seed)
    chosen = list(rare)
    for label, quota in quotas.items():
        pool = others.index[others == label].to_numpy()
        chosen.extend(rng.choice(pool, size=min(quota, len(pool)), replace=False))
    index = pd.Index(sorted(chosen))
    return X.loc[index], y.loc[index]


# Columns that describe the packets of a flow, for a class's "packet pattern".
PACKET_PATTERN_COLS: tuple[str, ...] = (
    "Tot Fwd Pkts",
    "Tot Bwd Pkts",
    "TotLen Fwd Pkts",
    "TotLen Bwd Pkts",
    "Fwd Header Len",
    "Bwd Header Len",
    "Init Fwd Win Byts",
    "Init Bwd Win Byts",
    config.FLOW_DURATION_COL,
)


def shape_signature(X: pd.DataFrame) -> pd.Series:
    """Return a 64-bit hash of each flow's shape columns; equal hash, same packets.

    Timing columns and Dst Port are left out (see `features.shape_columns`).
    """
    return pd.util.hash_pandas_object(X[shape_columns(X)], index=False).set_axis(
        X.index
    )


def class_shape_profile(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Return, per class, the flows, distinct shapes and the largest shape's share."""
    signature = pd.Series(shape_signature(X).to_numpy(), name="shape")
    labels = pd.Series(np.asarray(y), name="label")
    rows = {}
    for label, shapes in signature.groupby(labels, sort=False):
        sizes = shapes.value_counts()
        rows[label] = {
            "flows": len(shapes),
            "shapes": len(sizes),
            "largest shape": int(sizes.iloc[0]),
            "largest shape share": sizes.iloc[0] / len(shapes),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def packet_pattern(X: pd.DataFrame, y: pd.Series, label: str) -> pd.DataFrame:
    """Return the minimum and maximum of the packet columns for one class.

    The flow duration, in microseconds, is included among the columns.
    """
    flows = X.loc[
        np.asarray(y) == label, [c for c in PACKET_PATTERN_COLS if c in X.columns]
    ]
    return flows.agg(["min", "max"]).T
