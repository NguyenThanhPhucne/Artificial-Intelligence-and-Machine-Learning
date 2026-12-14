"""Test-set scoring, ablation variants and model interpretation helpers.

The test set stays out of every decision: models, hyper-parameters and selection
metrics are fixed on the training set by cross-validation. Ablations are scored with
the same cross-validation, so they explain the models without turning the test set
into a second validation set.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Mapping

import numpy as np
import pandas as pd
from imblearn.under_sampling import TomekLinks
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    cross_validate,
    learning_curve,
)
from sklearn.neighbors import KNeighborsClassifier

from . import config, data, models
from .features import CorrelationFilter, build_pipeline

SENTINEL_WINDOW_COLS = list(config.SENTINEL_NEGATIVE_COLS)
# Columns constant within each attack that plausibly describe the attacking host's TCP
# stack rather than brute-force behaviour: FTP flows always have Fwd Seg Size Min = 40,
# SSH flows 32, and both attacks share Init Fwd Win Byts = 26,883.
HOST_FINGERPRINT_COLS = [*SENTINEL_WINDOW_COLS, "Fwd Seg Size Min"]


def score_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Return the cross-validation metrics computed on one set of predictions.

    Parameters
    ----------
    y_true : pd.Series
        True labels.
    y_pred : np.ndarray
        Predicted labels.

    Returns
    -------
    dict[str, float]
        Accuracy, weighted and macro F1, macro precision and recall, FTP recall.
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_ftp": recall_score(
            y_true,
            y_pred,
            labels=[models.MINORITY_CLASS],
            average="macro",
            zero_division=0,
        ),
    }


def per_class_report(y_true: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    """Return precision, recall, F1 and support for each class as a table.

    Parameters
    ----------
    y_true : pd.Series
        True labels.
    y_pred : np.ndarray
        Predicted labels.

    Returns
    -------
    pd.DataFrame
        One row per class.
    """
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    classes = [c for c in report if c not in ("accuracy", "macro avg", "weighted avg")]
    return pd.DataFrame({c: report[c] for c in classes}).T


def inference_ms_per_1000(
    model: BaseEstimator, X: pd.DataFrame, repeats: int = 5
) -> float:
    """Return the median prediction time over several passes, per 1,000 flows.

    Parameters
    ----------
    model : BaseEstimator
        Fitted model with a ``predict`` method.
    X : pd.DataFrame
        Flows to predict.
    repeats : int
        Number of timed passes.

    Returns
    -------
    float
        Median wall-clock time, scaled to milliseconds per 1,000 flows.
    """
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict(X)
        timings.append(time.perf_counter() - start)
    return float(np.median(timings)) / len(X) * 1_000_000


def selected_pipeline(
    run: models.SearchRun, metric: str
) -> tuple[BaseEstimator, dict, int]:
    """Return an unfitted pipeline set to the search candidate best on ``metric``.

    The search already scored every candidate on every metric, so choosing by macro
    instead of weighted F1 needs no new search: take the arg-max of the stored
    cross-validation means.

    Parameters
    ----------
    run : models.SearchRun
        Finished hyper-parameter search.
    metric : str
        Scorer name as stored in ``cv_results_`` (without the ``mean_test_`` prefix).

    Returns
    -------
    tuple[BaseEstimator, dict, int]
        Unfitted pipeline, its parameters and the candidate index.
    """
    results = run.search.cv_results_
    index = int(np.argmax(results[f"mean_test_{metric}"]))
    params = results["params"][index]
    return clone(run.search.estimator).set_params(**params), params, index


def fit_timed(
    pipeline: BaseEstimator, X: pd.DataFrame, y: pd.Series
) -> tuple[BaseEstimator, float]:
    """Fit a pipeline, ignoring convergence warnings, and time the fit.

    Parameters
    ----------
    pipeline : BaseEstimator
        Unfitted pipeline.
    X : pd.DataFrame
        Training features.
    y : pd.Series
        Training labels.

    Returns
    -------
    tuple[BaseEstimator, float]
        The fitted pipeline and the fit time in seconds.
    """
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        pipeline.fit(X, y)
    return pipeline, time.perf_counter() - start


def variant_pipeline(
    run: models.SearchRun,
    X: pd.DataFrame,
    variant: str,
    params: dict | None = None,
) -> tuple[BaseEstimator, pd.DataFrame]:
    """Rebuild the selected model of a search for one ablation variant.

    Variants keep the given (by default the refit) hyper-parameters and change
    exactly one thing:

    * ``"main"``: the tuned pipeline as selected (no Dst Port, SMOTE).
    * ``"with_dst_port"``: Dst Port added back as a numeric feature.
    * ``"no_window_sizes"``: Init Fwd/Bwd Win Byts removed (suspected attacker
      fingerprint).
    * ``"no_host_fingerprint"``: window sizes and Fwd Seg Size Min removed together.
    * ``"class_weight"``: no SMOTE; class weights inversely proportional to frequency.
    * ``"no_resampling"``: no SMOTE and no class weights.
    * ``"tomek_links"``: SMOTE replaced by Tomek-link under-sampling.
    * ``"corr_filter_0.70"``, ``"corr_filter_0.95"``: numeric columns whose Spearman
      |rho| with an earlier kept column reaches the threshold are dropped inside
      each training fold.

    Tomek links are pairs of nearest neighbours with different labels. Removing the
    majority-class member of each pair cleans the class boundary instead of inventing
    minority flows. Like SMOTE it is distance-based, so it runs after scaling and
    only during fit.

    Parameters
    ----------
    run : models.SearchRun
        Finished search whose model is rebuilt.
    X : pd.DataFrame
        Training features.
    variant : str
        Variant name from the list above.
    params : dict or None
        Pipeline parameters to keep; defaults to the search's refit parameters.

    Returns
    -------
    tuple[BaseEstimator, pd.DataFrame]
        Unfitted pipeline and the feature frame it must be fitted on.
    """
    # `params` lets a caller ablate the setting it reports (e.g. the macro-F1 choice);
    # without it the search's refit setting (best weighted F1) is used.
    params = run.search.best_params_ if params is None else params
    model_params = {
        k.removeprefix("model__"): v
        for k, v in params.items()
        if k.startswith("model__")
    }
    other_params = {
        k: v for k, v in params.items() if not k.startswith(("model__", "resample__"))
    }
    resample_params = {k: v for k, v in params.items() if k.startswith("resample__")}
    estimator = clone(models.default_estimators()[run.name]).set_params(**model_params)

    X_variant = X
    include_port = variant == "with_dst_port"
    sampler = models.make_smote()
    if variant == "no_window_sizes":
        X_variant = X.drop(columns=SENTINEL_WINDOW_COLS)
    elif variant == "no_host_fingerprint":
        X_variant = X.drop(columns=HOST_FINGERPRINT_COLS)
    elif variant == "class_weight":
        if not models.supports_class_weight(run.name):
            raise ValueError(f"{run.name} has no class_weight parameter")
        estimator.set_params(class_weight="balanced")
        sampler = None
    elif variant == "no_resampling":
        sampler = None
    elif variant == "tomek_links":
        sampler = TomekLinks(sampling_strategy="auto", n_jobs=1)
    elif variant.startswith("corr_filter_"):
        threshold = float(variant.removeprefix("corr_filter_"))
        if threshold not in config.CORRELATION_THRESHOLDS:
            raise ValueError(f"Unknown variant {variant!r}")
    elif variant not in ("main", "with_dst_port"):
        raise ValueError(f"Unknown variant {variant!r}")

    pipeline = build_pipeline(
        X_variant, estimator, sampler=sampler, include_dst_port=include_port
    )
    if variant.startswith("corr_filter_"):
        pipeline.set_params(
            preprocess__numeric__corr_filter=CorrelationFilter(threshold)
        )
    keep_smote_params = variant in (
        "main",
        "with_dst_port",
        "no_window_sizes",
        "no_host_fingerprint",
    ) or (variant.startswith("corr_filter_"))
    pipeline.set_params(
        **other_params, **(resample_params if keep_smote_params else {})
    )
    return pipeline, X_variant


def cross_validated(
    pipeline: BaseEstimator, X: pd.DataFrame, y: pd.Series
) -> dict[str, float]:
    """Return the mean and standard deviation of every scorer over the standard folds.

    Parameters
    ----------
    pipeline : BaseEstimator
        Unfitted pipeline.
    X : pd.DataFrame
        Training features.
    y : pd.Series
        Training labels.

    Returns
    -------
    dict[str, float]
        ``<metric>_mean`` and ``<metric>_std`` for each scorer.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        result = cross_validate(
            pipeline, X, y, cv=models.cv_splitter(), scoring=models.scorers(), n_jobs=-1
        )
    summary = {}
    for metric in models.scorers():
        summary[f"{metric}_mean"] = float(np.mean(result[f"test_{metric}"]))
        summary[f"{metric}_std"] = float(np.std(result[f"test_{metric}"]))
    return summary


def impurity_importance(model: BaseEstimator) -> pd.Series:
    """Return the impurity importance of a fitted tree-based pipeline, per feature.

    Parameters
    ----------
    model : BaseEstimator
        Fitted pipeline whose last step has ``feature_importances_``.

    Returns
    -------
    pd.Series
        Importance indexed by the fitted feature names.
    """
    names = model.named_steps["preprocess"].get_feature_names_out()
    return pd.Series(model.named_steps["model"].feature_importances_, index=names)


def _compact(value: object) -> str:
    """Return a compact printable form of a pipeline parameter value."""
    if callable(getattr(value, "func", None)):
        return "symlog"
    if hasattr(value, "fit"):
        return type(value).__name__
    return f"{value:.4g}" if isinstance(value, float) else str(value).replace(" ", "")


def selected_params_table(
    params_by_model: Mapping[str, dict], runs: Mapping[str, models.SearchRun]
) -> pd.DataFrame:
    """Return the settings in use for each model, listing only non-default values.

    Parameters
    ----------
    params_by_model : Mapping[str, dict]
        Selected pipeline parameters keyed by algorithm name.
    runs : Mapping[str, SearchRun]
        Searches whose untuned pipeline holds scikit-learn's defaults.

    Returns
    -------
    pd.DataFrame
        Columns ``model``, ``model settings`` and ``SMOTE``.
    """
    prep_names = {
        "preprocess__numeric__log": "transform",
        "preprocess__numeric__scale": "scaler",
    }
    rows = []
    for name, params in params_by_model.items():
        defaults = runs[name].search.estimator.get_params()
        changed = {
            key: value
            for key, value in params.items()
            if _compact(value) != _compact(defaults.get(key))
        }
        settings = [
            f"{key.split('__')[-1]}={_compact(value)}"
            for key, value in changed.items()
            if key.startswith("model__")
        ]
        settings += [
            f"{prep_names[key]}={_compact(value)}"
            for key, value in changed.items()
            if key in prep_names
        ]
        target = next(iter(params["resample__sampling_strategy"].values()))
        smote = f"{target:,} FTP, k={params['resample__k_neighbors']}"
        rows.append(
            {"model": name, "model settings": ", ".join(settings), "SMOTE": smote}
        )
    return pd.DataFrame(rows)


def importance_table(model: BaseEstimator, top: int = 15) -> pd.DataFrame:
    """Return the impurity importance of a fitted tree-based pipeline, largest first.

    Impurity importance favours features with many split points and under-rates
    features that have a near-copy, so it shows what the model uses rather than what
    matters in the traffic.

    Parameters
    ----------
    model : BaseEstimator
        Fitted pipeline with ``preprocess`` and ``model`` steps.
    top : int
        Number of features to keep.

    Returns
    -------
    pd.DataFrame
        Column ``impurity_importance``, indexed by feature name.
    """
    fitted_names = model.named_steps["preprocess"].get_feature_names_out()
    impurity = pd.Series(
        model.named_steps["model"].feature_importances_, index=fitted_names
    )
    table = impurity.rename("impurity_importance").to_frame()
    return table.sort_values("impurity_importance", ascending=False).head(top)


def tree_rules_in_original_units(pipeline: BaseEstimator, max_depth: int = 3) -> str:
    """Return the top rules of a fitted decision tree with thresholds in raw units.

    The tree is trained on standardised inputs, so its thresholds are z-scores
    ("<= 1.43"). Each numeric split is converted back with the inverse of the
    StandardScaler (x = z * scale + mean); this is valid only while the symlog step
    is a pass-through, which is checked first.

    Parameters
    ----------
    pipeline : BaseEstimator
        Fitted pipeline whose ``model`` step is a decision tree.
    max_depth : int
        Depth at which deeper subtrees are truncated.

    Returns
    -------
    str
        Indented if/else rules, one per line.
    """
    preprocess = pipeline.named_steps["preprocess"]
    numeric = preprocess.named_transformers_["numeric"]
    if numeric.named_steps["log"] != "passthrough":
        raise ValueError(
            "Thresholds can only be inverted when the symlog step is disabled"
        )
    names = list(preprocess.get_feature_names_out())
    n_protocol = len(preprocess.named_transformers_["protocol"].get_feature_names_out())
    scaler = numeric.named_steps["scale"]
    tree = pipeline.named_steps["model"].tree_
    classes = pipeline.named_steps["model"].classes_

    def raw_threshold(feature: int, z: float) -> str:
        if feature < n_protocol:  # one-hot Protocol column: 0/1 indicator
            return f"{names[feature]} is {'not set' if z < 0.5 else 'set'}"
        j = feature - n_protocol
        return f"{z * scale[j] + mean[j]:,.2f}"

    scale, mean = scaler.scale_, scaler.mean_
    lines: list[str] = []

    def walk(node: int, depth: int) -> None:
        indent = "|   " * depth
        if tree.children_left[node] == -1 or depth == max_depth:
            counts = tree.value[node][0]
            label = classes[int(np.argmax(counts))]
            suffix = "" if tree.children_left[node] == -1 else " (subtree truncated)"
            lines.append(f"{indent}→ {label}{suffix}")
            return
        feature, z = tree.feature[node], tree.threshold[node]
        value = raw_threshold(feature, z)
        lines.append(f"{indent}if {names[feature]} <= {value}:")
        walk(tree.children_left[node], depth + 1)
        lines.append(f"{indent}else ({names[feature]} > {value}):")
        walk(tree.children_right[node], depth + 1)

    walk(0, 0)
    return "\n".join(lines)


# --- Cross-validation splitters, regularisation and learning curves ----------------


def fold_composition(
    y: pd.Series, minority: str = models.MINORITY_CLASS
) -> pd.DataFrame:
    """Count the minority-class flows in each validation fold under three splitters.

    With only 37 FTP-BruteForce flows in the training set, plain KFold can leave a
    fold with far fewer FTP flows than another, so per-fold FTP scores would vary for
    reasons unrelated to the model. Stratification gives every fold the same share of
    each class.

    Parameters
    ----------
    y : pd.Series
        Training labels.
    minority : str
        Class whose flows are counted.

    Returns
    -------
    pd.DataFrame
        One row per splitter, one column per fold, plus ``min`` and ``max``.
    """
    splitters = {
        "KFold (no shuffle)": KFold(n_splits=config.CV_FOLDS),
        "KFold (shuffled)": KFold(
            n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED
        ),
        "StratifiedKFold (shuffled)": models.cv_splitter(),
    }
    dummy = np.zeros(len(y))
    rows = {}
    for name, splitter in splitters.items():
        rows[name] = [
            int((y.iloc[val] == minority).sum()) for _, val in splitter.split(dummy, y)
        ]
    table = pd.DataFrame(
        rows, index=[f"fold {k + 1}" for k in range(config.CV_FOLDS)]
    ).T
    table["min"], table["max"] = table.min(axis=1), table.max(axis=1)
    return table


def splitter_scores(
    pipeline: BaseEstimator, X: pd.DataFrame, y: pd.Series
) -> pd.DataFrame:
    """Score one pipeline with ``cross_val_score`` under KFold and StratifiedKFold.

    Mean and standard deviation of accuracy and macro F1 are reported so the effect
    of the splitter on the spread of the scores is visible.

    Parameters
    ----------
    pipeline : BaseEstimator
        Unfitted pipeline; cloned for every fit.
    X : pd.DataFrame
        Training features.
    y : pd.Series
        Training labels.

    Returns
    -------
    pd.DataFrame
        One row per splitter and metric, with mean, std and per-fold scores.
    """
    splitters = {
        "KFold (shuffled)": KFold(
            n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED
        ),
        "StratifiedKFold (shuffled)": models.cv_splitter(),
    }
    rows = []
    for name, splitter in splitters.items():
        for metric in ("accuracy", "f1_macro"):
            scores = cross_val_score(
                clone(pipeline), X, y, cv=splitter, scoring=metric, n_jobs=-1
            )
            rows.append(
                {
                    "splitter": name,
                    "metric": metric,
                    "mean": scores.mean(),
                    "std": scores.std(),
                    "per_fold": ", ".join(f"{v:.4f}" for v in scores),
                }
            )
    return pd.DataFrame(rows)


def regularisation_comparison(
    run: models.SearchRun,
    X: pd.DataFrame,
    y: pd.Series,
    params: dict,
    extra_c: tuple[float, ...] = (1.0, 0.1, 0.01),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare L2 (ridge) and L1 (lasso) penalties for the selected Logistic Regression.

    Every selected setting (transform, SMOTE) is kept; only the penalty and its
    strength change, with the saga solver because it supports both. The penalty is
    set through ``l1_ratio`` (0 gives L2, 1 gives L1). C is the inverse of the
    regularisation strength, so a smaller C shrinks more; besides the selected C,
    stronger penalties show how L1 removes features while L2 only shrinks them. The
    saga tolerance is 1e-3 because the default 1e-4 is very slow here.

    For each setting the features whose coefficient is exactly zero for every class
    (L1's embedded feature selection) are counted, and training- and validation-fold
    macro F1 are reported so a change in over-fitting is visible.

    Parameters
    ----------
    run : models.SearchRun
        Finished Logistic Regression search.
    X : pd.DataFrame
        Training features.
    y : pd.Series
        Training labels.
    params : dict
        Selected pipeline parameters; must contain ``model__C``.
    extra_c : tuple[float, ...]
        Additional C values to compare.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Scores per setting, and coefficients at the selected C for each penalty.
    """
    rows, coefficients = [], {}
    c_values = (float(params["model__C"]), *extra_c)
    for c in c_values:
        for label, ratio in (("L2 (ridge)", 0.0), ("L1 (lasso)", 1.0)):
            pipeline = clone(run.search.estimator).set_params(**params)
            pipeline.set_params(
                model=LogisticRegression(
                    C=c,
                    l1_ratio=ratio,
                    solver="saga",
                    tol=1e-3,
                    max_iter=5_000,
                    random_state=config.SEED,
                )
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                cv = cross_validate(
                    pipeline,
                    X,
                    y,
                    cv=models.cv_splitter(),
                    scoring="f1_macro",
                    return_train_score=True,
                    n_jobs=-1,
                )
                fitted = clone(pipeline).fit(X, y)
            coef = pd.DataFrame(
                fitted.named_steps["model"].coef_.T,
                index=fitted.named_steps["preprocess"].get_feature_names_out(),
                columns=fitted.named_steps["model"].classes_,
            )
            if c == c_values[0]:
                coefficients[label] = coef
            zero = (coef.abs() < 1e-10).all(axis=1)
            rows.append(
                {
                    "C": c,
                    "penalty": label,
                    "train_f1_macro": cv["train_score"].mean(),
                    "cv_f1_macro_mean": cv["test_score"].mean(),
                    "cv_f1_macro_std": cv["test_score"].std(),
                    "features_removed": int(zero.sum()),
                    "features_used": int((~zero).sum()),
                }
            )
    return pd.DataFrame(rows), pd.concat(coefficients, axis=1)


def learning_curve_table(
    pipeline: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    sizes: tuple[float, ...] = (0.3, 0.45, 0.6, 0.8, 1.0),
) -> pd.DataFrame:
    """Return training- and validation-fold macro F1 as the training set grows.

    The standard stratified folds are used, and each training fold is shuffled before
    its first n flows are taken, so small subsets still contain FTP-BruteForce. The
    smallest size is 30% because below that a fold would hold fewer FTP flows than
    SMOTE's neighbour count and the pipeline could not be fitted.

    Parameters
    ----------
    pipeline : BaseEstimator
        Unfitted pipeline; cloned for every fit.
    X : pd.DataFrame
        Training features.
    y : pd.Series
        Training labels.
    sizes : tuple[float, ...]
        Fractions of each training fold to use.

    Returns
    -------
    pd.DataFrame
        Training flows, with mean and std of training and validation scores.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        n, train, valid = learning_curve(
            clone(pipeline),
            X,
            y,
            train_sizes=list(sizes),
            cv=models.cv_splitter(),
            scoring="f1_macro",
            shuffle=True,
            random_state=config.SEED,
            n_jobs=-1,
            error_score=np.nan,
        )
    return pd.DataFrame(
        {
            "train_flows": n,
            "train_mean": np.nanmean(train, axis=1),
            "train_std": np.nanstd(train, axis=1),
            "valid_mean": np.nanmean(valid, axis=1),
            "valid_std": np.nanstd(valid, axis=1),
        }
    )


# --- Model selection, neighbour distances and unseen day ---------------------------


def apply_selection_rule(
    cv_mean: pd.Series, cv_std: pd.Series, inference_ms: pd.Series
) -> tuple[str, list[str]]:
    """Pick the model with the highest CV macro F1, breaking near-ties by speed.

    Models within one standard deviation of the leader tie, and the fastest tied
    model wins. The rule is fixed before any test score is seen.

    Parameters
    ----------
    cv_mean : pd.Series
        Mean CV macro F1 per model.
    cv_std : pd.Series
        Standard deviation of CV macro F1 per model.
    inference_ms : pd.Series
        Inference time per model.

    Returns
    -------
    tuple[str, list[str]]
        Chosen model and the tied models in the order given.
    """
    leader = cv_mean.idxmax()
    tied = cv_mean[cv_mean >= cv_mean[leader] - cv_std[leader]].index.tolist()
    return inference_ms[tied].idxmin(), tied


def seed_stability(
    pipelines: Mapping[str, BaseEstimator],
    X: pd.DataFrame,
    y: pd.Series,
    seeds: tuple[int, ...] = (42, 0, 1, 2, 3),
) -> pd.DataFrame:
    """Re-score fixed pipelines with stratified 5-fold CV under other shuffling seeds.

    The selection rule compares CV means that differ in the fourth decimal, and one
    FTP flow moves a fold's macro F1 by about 0.02, so the choice is checked against
    other assignments of flows to folds. Nothing is re-tuned: each pipeline keeps its
    settings and is cloned, so only the folds change. Seed 42 reproduces the standard
    folds and must give the original scores.

    Parameters
    ----------
    pipelines : Mapping[str, BaseEstimator]
        Unfitted pipelines by model name.
    X : pd.DataFrame
        Training features.
    y : pd.Series
        Training labels.
    seeds : tuple[int, ...]
        Shuffling seeds for the folds.

    Returns
    -------
    pd.DataFrame
        One row per model and seed, with mean and std of CV macro F1.
    """
    rows = []
    for name, pipeline in pipelines.items():
        for seed in seeds:
            folds = StratifiedKFold(
                n_splits=config.CV_FOLDS, shuffle=True, random_state=seed
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                scores = cross_val_score(
                    clone(pipeline), X, y, cv=folds, scoring="f1_macro", n_jobs=-1
                )
            rows.append(
                {
                    "model": name,
                    "seed": seed,
                    "cv_f1_macro": scores.mean(),
                    "cv_f1_macro_std": scores.std(ddof=0),
                }
            )
    return pd.DataFrame(rows)


def nearest_train_distance(
    preprocess,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_other: pd.DataFrame,
    p: int = 2,
) -> pd.DataFrame:
    """Return each row's distance to its nearest training flow and that flow's label.

    Distances are measured in the space the k-NN model works in: ``preprocess`` is
    the already fitted first step of its pipeline. It is not refitted, because
    refitting on another set would change the scale and so the distances.

    Parameters
    ----------
    preprocess : transformer
        Fitted preprocessing step of the k-NN pipeline.
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training labels.
    X_other : pd.DataFrame
        Flows to measure.
    p : int
        Minkowski power of the k-NN model.

    Returns
    -------
    pd.DataFrame
        Columns ``distance`` and ``neighbour_label``, indexed like ``X_other``.
    """
    finder = KNeighborsClassifier(n_neighbors=1, p=p)
    finder.fit(preprocess.transform(X_train), y_train.to_numpy())
    distance, index = finder.kneighbors(preprocess.transform(X_other))
    return pd.DataFrame(
        {
            "distance": distance[:, 0],
            "neighbour_label": y_train.to_numpy()[index[:, 0]],
        },
        index=X_other.index,
    )


def train_self_distance(
    preprocess, X_train: pd.DataFrame, y_train: pd.Series, p: int = 2
) -> pd.DataFrame:
    """Return nearest-neighbour distances for the training flows, leaving each out.

    Calling ``kneighbors`` without a query makes scikit-learn skip the point itself,
    so an exact copy elsewhere in the training set still counts as distance 0.

    Parameters
    ----------
    preprocess : transformer
        Fitted preprocessing step of the k-NN pipeline.
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training labels.
    p : int
        Minkowski power of the k-NN model.

    Returns
    -------
    pd.DataFrame
        Columns ``distance`` and ``neighbour_label``, indexed like ``X_train``.
    """
    finder = KNeighborsClassifier(n_neighbors=1, p=p)
    finder.fit(preprocess.transform(X_train), y_train.to_numpy())
    distance, index = finder.kneighbors()
    return pd.DataFrame(
        {
            "distance": distance[:, 0],
            "neighbour_label": y_train.to_numpy()[index[:, 0]],
        },
        index=X_train.index,
    )


def distance_summary(
    dist: pd.DataFrame, labels: pd.Series, thresholds: tuple[float, ...] = (1e-3, 1e-2)
) -> pd.DataFrame:
    """Summarise nearest-training-flow distances per true class and for all flows.

    Each row gives the flow count, median and 90th percentile distance, the share
    closer than each threshold, and the share whose nearest training flow has the
    same class.

    Parameters
    ----------
    dist : pd.DataFrame
        Output of ``nearest_train_distance`` or ``train_self_distance``.
    labels : pd.Series
        True class of each flow, in the order of ``dist``.
    thresholds : tuple[float, ...]
        Distances for the "share closer than" columns.

    Returns
    -------
    pd.DataFrame
        One row per class plus ``"All"``.
    """
    frame = dist.assign(label=np.asarray(labels))
    rows = {}
    for name, part in [*frame.groupby("label", sort=False), ("All", frame)]:
        row = {
            "flows": len(part),
            "median": part["distance"].median(),
            "p90": part["distance"].quantile(0.9),
        }
        row.update(
            {f"share < {t:g}": (part["distance"] < t).mean() for t in thresholds}
        )
        row["neighbour same class"] = (part["neighbour_label"] == part["label"]).mean()
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def time_split_row(
    model, X_test: pd.DataFrame, y_test: pd.Series, window: tuple[int, int]
) -> dict[str, float]:
    """Score a fitted model on the time-ordered test set and locate its errors.

    A false alarm is a benign flow given an attack label. False alarms inside
    ``window`` (first to last SSH flow, in seconds of the day) are counted
    separately, because benign-labelled flows that appear only while an attack runs
    may be attack traffic that CIC labelled benign (Liu et al.).

    Parameters
    ----------
    model : estimator
        Fitted classifier.
    X_test : pd.DataFrame
        Time-ordered test features, including the timestamp column.
    y_test : pd.Series
        True labels.
    window : tuple[int, int]
        First and last second of the day of the SSH attack.

    Returns
    -------
    dict[str, float]
        Error counts, false alarms (total and in the window), missed attacks, the
        lowest attack recall and macro F1.
    """
    predicted = np.asarray(model.predict(X_test), dtype=object)
    truth = y_test.astype(str).to_numpy()
    benign = truth == "Benign"
    false_alarm = benign & (predicted != "Benign")
    when = data.seconds_of_day(X_test[config.TIMESTAMP_COL]).to_numpy()
    in_window = (when >= window[0]) & (when <= window[1])
    recalls = [
        float((predicted[truth == c] == c).mean())
        for c in sorted(set(truth) - {"Benign"})
    ]
    return {
        "errors": int((predicted != truth).sum()),
        "false alarms": int(false_alarm.sum()),
        "false alarms in SSH window": int((false_alarm & in_window).sum()),
        "missed attacks": int((~benign & (predicted == "Benign")).sum()),
        "attack recall min": min(recalls),
        "macro F1": f1_score(truth, predicted, average="macro"),
    }


def unseen_day_report(model, flows: pd.DataFrame) -> pd.DataFrame:
    """Return how a fitted model labels each true class of a new day's traffic.

    Rows are the true labels of the new day, including attack types the model never
    saw. For an unseen attack, the "predicted Benign" share is the share the
    detector would miss.

    Parameters
    ----------
    model : estimator
        Fitted classifier.
    flows : pd.DataFrame
        Labelled flows of the new day.

    Returns
    -------
    pd.DataFrame
        Flow count and the share predicted as each of the three classes.
    """
    X = flows.drop(columns=[config.LABEL_COL])
    predicted = pd.Series(model.predict(X), index=flows.index)
    table = pd.crosstab(flows[config.LABEL_COL], predicted, normalize="index")
    for cls in ("Benign", "FTP-BruteForce", "SSH-Bruteforce"):
        if cls not in table.columns:
            table[cls] = 0.0
    table = table[["Benign", "FTP-BruteForce", "SSH-Bruteforce"]].add_prefix(
        "predicted "
    )
    table.insert(0, "flows", flows[config.LABEL_COL].value_counts())
    table.index.name = "true label"
    return table


def final_comparison_table(
    selection: pd.DataFrame, nofp_cv: Mapping[str, float], order: list[str]
) -> pd.DataFrame:
    """Build the main results table comparing all algorithms.

    The re-tuned score without the host fingerprint is shown rather than the drop
    with the original settings, because re-tuning recovers most of the drop. Scores
    are formatted as text for reading: five decimals for the cross-validated score,
    so k-NN's tiny spread does not print as "1.0 ± 0.0".

    Parameters
    ----------
    selection : pd.DataFrame
        One row per model, with settings re-selected by macro F1.
    nofp_cv : Mapping[str, float]
        Cross-validated macro F1 per model after its search is rerun without the
        attacking hosts' TCP settings.
    order : list[str]
        Model names in the order of the rows.

    Returns
    -------
    pd.DataFrame
        Formatted comparison table, one row per model.
    """

    def fixed(values: pd.Series, digits: int) -> pd.Series:
        return values.map(f"{{:.{digits}f}}".format)

    table = pd.DataFrame(
        {
            "CV macro F1": fixed(selection["cv_f1_macro (macro-selected)"], 5)
            + " ± "
            + fixed(selection["cv_f1_macro_std"], 5),
            "Test accuracy": fixed(selection["test_accuracy"], 5),
            "Test macro F1": fixed(selection["test_f1_macro"], 4),
            "Test errors (of 15,000)": selection["test_errors"],
            "Test FTP recall": selection["test_recall_ftp"],
            "Training time (s)": selection["fit_seconds"].round(2),
            "Inference (ms / 1,000 flows)": selection["inference_ms_per_1000"].round(2),
            "CV macro F1 re-tuned without host fingerprint": fixed(
                pd.Series(nofp_cv), 5
            ),
        }
    )
    return table.reindex(order)
