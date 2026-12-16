"""Model definitions, search spaces, scoring and timing for seven classifiers.

The algorithms learn in different ways (linear, single tree, bagged trees, boosted
trees, distance-based, probabilistic, maximum-margin). All share one preprocessing
pipeline, the same cross-validation folds and the same scorers, so score differences
come from the algorithms, not the setup.
"""

from __future__ import annotations

import hashlib
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy.stats import loguniform, randint
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config
from .features import build_pipeline, symlog_transformer

LOGREG, TREE, FOREST = "Logistic Regression", "Decision Tree", "Random Forest"
KNN, NAIVE_BAYES = "k-Nearest Neighbours", "Gaussian Naive Bayes"
SVM, BOOSTING = "Support Vector Machine", "Gradient Boosting"
# Every table and figure uses this order.
MODEL_NAMES = (TREE, FOREST, NAIVE_BAYES, KNN, LOGREG, SVM, BOOSTING)
ALL_MODEL_NAMES = MODEL_NAMES
MINORITY_CLASS = "FTP-BruteForce"
REFIT_METRIC = "f1_weighted"


def cv_splitter(seed: int = config.SEED) -> StratifiedKFold:
    """Return the 5-fold stratified splitter shared by every model and experiment.

    A fixed seed makes the folds random but identical across models; different folds
    would add fold-to-fold noise to the comparison.
    """
    return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=seed)


def scorers() -> dict[str, object]:
    """Return the metrics recorded in every cross-validation.

    Benign is 85% of the data, so the selection metric (weighted F1) can stay near 1.0
    while the rare class is missed; macro F1, macro recall and the recall of
    FTP-BruteForce alone are recorded as well.
    """
    return {
        "accuracy": "accuracy",
        "f1_weighted": "f1_weighted",
        "f1_macro": "f1_macro",
        "recall_macro": "recall_macro",
        "precision_macro": "precision_macro",
        "recall_ftp": make_scorer(
            recall_score, labels=[MINORITY_CLASS], average="macro", zero_division=0
        ),
    }


def make_smote(seed: int = config.SEED) -> SMOTE:
    """Return a SMOTE sampler that oversamples only FTP-BruteForce, to a capped size.

    FTP has about 30 flows per training fold, so balancing it to the majority size would
    interpolate ~50,000 synthetic points from 30 real ones. The target size and
    k_neighbors are tuned in the search; k must stay below the ~30 FTP flows in a fold.
    """
    return SMOTE(
        sampling_strategy={MINORITY_CLASS: 1_000}, k_neighbors=5, random_state=seed
    )


def default_estimators(seed: int = config.SEED) -> dict[str, BaseEstimator]:
    """Return each algorithm with seeded scikit-learn defaults, the untuned baseline.

    Logistic Regression needs max_iter=2,000 because lbfgs does not converge in 100
    iterations here. The SVC gets max_iter=1,000,000 so a search terminates: libsvm has
    no default limit, and converged fits needed at most about 6,300 iterations.
    """
    return {
        LOGREG: LogisticRegression(max_iter=2_000, random_state=seed),
        TREE: DecisionTreeClassifier(random_state=seed),
        FOREST: RandomForestClassifier(random_state=seed, n_jobs=1),
        KNN: KNeighborsClassifier(n_jobs=1),
        NAIVE_BAYES: GaussianNB(),
        SVM: SVC(random_state=seed, cache_size=1_000, max_iter=1_000_000),
        BOOSTING: HistGradientBoostingClassifier(random_state=seed),
    }


def supports_class_weight(name: str) -> bool:
    """Return whether the algorithm can re-weight classes itself.

    k-NN and Gaussian Naive Bayes cannot.
    """
    return "class_weight" in default_estimators()[name].get_params()


def _smote_space() -> dict[str, list]:
    targets = [{MINORITY_CLASS: n} for n in (500, 1_000, 2_000)]
    return {"resample__sampling_strategy": targets, "resample__k_neighbors": [3, 5]}


def search_spaces() -> dict[str, dict[str, object]]:
    """Return the hyper-parameter distributions sampled for each algorithm.

    Every space also holds the SMOTE target size and k_neighbors. k for k-NN stops at
    15, below the ~30 FTP flows in a fold.
    """
    return {
        LOGREG: {
            "model__C": loguniform(1e-3, 1e2),
            "preprocess__numeric__log": ["passthrough", symlog_transformer()],
            **_smote_space(),
        },
        TREE: {
            "model__max_depth": [None, 5, 10, 15, 20, 30],
            "model__min_samples_leaf": randint(1, 30),
            "model__criterion": ["gini", "entropy"],
            **_smote_space(),
        },
        FOREST: {
            "model__n_estimators": randint(100, 401),
            "model__max_depth": [None, 10, 20, 30],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", "log2", 0.3],
            **_smote_space(),
        },
        KNN: {
            "model__n_neighbors": [1, 3, 5, 7, 9, 11, 15],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
            "preprocess__numeric__scale": [StandardScaler(), MinMaxScaler()],
            "preprocess__numeric__log": ["passthrough", symlog_transformer()],
            **_smote_space(),
        },
        NAIVE_BAYES: {
            "model__var_smoothing": loguniform(1e-12, 1e-1),
            "preprocess__numeric__log": ["passthrough", symlog_transformer()],
            **_smote_space(),
        },
        SVM: {
            "model__kernel": ["linear", "rbf"],
            "model__C": loguniform(1e-2, 1e3),
            "model__class_weight": [None, "balanced"],
            "preprocess__numeric__log": ["passthrough", symlog_transformer()],
            **_smote_space(),
        },
        BOOSTING: {
            "model__learning_rate": loguniform(1e-2, 3e-1),
            "model__max_iter": randint(100, 501),
            "model__max_depth": [None, 3, 5, 8],
            "model__min_samples_leaf": randint(5, 51),
            "model__l2_regularization": loguniform(1e-6, 1.0),
            **_smote_space(),
        },
    }


def _readable(value: object) -> object:
    """Return a short printable form of one search-space or selected value."""
    if callable(getattr(value, "func", None)):
        return "symlog"
    if isinstance(value, dict):
        return f"{next(iter(value.values())):,} FTP flows"
    if isinstance(value, (StandardScaler, MinMaxScaler)):
        return type(value).__name__
    return round(value, 4) if isinstance(value, float) else value


def _label(param: str) -> str:
    """Return a short name for a pipeline parameter such as ``model__C``."""
    return (
        param.replace("model__", "")
        .replace("resample__", "SMOTE ")
        .replace("preprocess__numeric__log", "numeric transform")
        .replace("preprocess__numeric__scale", "scaler")
    )


def describe_params(params: dict[str, object]) -> dict[str, object]:
    """Return pipeline parameters with short names and printable values."""
    return {_label(key): _readable(value) for key, value in params.items()}


def _describe_values(dist: object) -> str:
    """Return a scipy distribution or a list of candidates as short text."""
    if hasattr(dist, "dist"):
        return f"{dist.dist.name}({dist.args[0]:g}, {dist.args[1]:g})"
    return ", ".join(str(_readable(v)) for v in dist)


def search_space_table() -> pd.DataFrame:
    """Return one row per searched parameter of every algorithm."""
    rows = []
    for name, space in search_spaces().items():
        for param, dist in space.items():
            rows.append(
                {
                    "model": name,
                    "parameter": _label(param),
                    "values searched": _describe_values(dist),
                }
            )
    return pd.DataFrame(rows)


def best_params_table(runs: dict[str, SearchRun]) -> pd.DataFrame:
    """Return the setting each search selected, one row per parameter."""
    rows = []
    for name, run in runs.items():
        for param, value in describe_params(run.search.best_params_).items():
            rows.append({"model": name, "parameter": param, "selected value": value})
    return pd.DataFrame(rows)


def dummy_baselines(
    X: pd.DataFrame, y: pd.Series, seed: int = config.SEED
) -> pd.DataFrame:
    """Score chance level with a majority-class and a stratified random classifier.

    A class never predicted in a fold has undefined precision, scored 0; the warning
    is silenced, and n_jobs=1 keeps the filter in this process.

    Parameters
    ----------
    X : pd.DataFrame
        Training features.
    y : pd.Series
        Training labels.
    seed : int
        Random state for the classifiers and the folds.

    Returns
    -------
    pd.DataFrame
        One row per strategy; mean and standard deviation of each metric.
    """
    rows = {}
    for strategy in ("most_frequent", "stratified"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UndefinedMetricWarning)
            result = pd.DataFrame(
                cross_validate(
                    DummyClassifier(strategy=strategy, random_state=seed),
                    X,
                    y,
                    cv=cv_splitter(seed),
                    scoring=scorers(),
                    n_jobs=1,
                )
            )
        scores = result.filter(like="test_")
        rows[strategy] = pd.concat(
            [scores.mean().add_suffix("_mean"), scores.std(ddof=0).add_suffix("_std")]
        )
    return pd.DataFrame(rows).T


@dataclass
class SearchRun:
    """A finished hyper-parameter search with its timings.

    Attributes
    ----------
    name : str
        Algorithm name from `MODEL_NAMES`.
    search : RandomizedSearchCV
        Fitted search; `best_estimator_` is refitted on the whole training set.
    search_seconds : float
        Wall-clock time of the search.
    fit_seconds : float
        Time of the single refit of the best setting on the training set.
    predict_ms_per_1000 : float
        Inference time in milliseconds per 1,000 flows.
    """

    name: str
    search: RandomizedSearchCV
    search_seconds: float
    fit_seconds: float
    predict_ms_per_1000: float


def make_search(
    name: str,
    X: pd.DataFrame,
    n_iter: int = config.N_SEARCH_ITER,
    seed: int = config.SEED,
) -> RandomizedSearchCV:
    """Return the unfitted randomized search for one algorithm.

    Notebook 03 builds the same object in a cell; this copy serves callers that only
    need the search (notebook 04, `predict.py`) when no cache exists.

    Parameters
    ----------
    name : str
        Algorithm name from `MODEL_NAMES`.
    X : pd.DataFrame
        Training features, used to choose the pipeline columns.
    n_iter : int
        Number of settings sampled.
    seed : int
        Random state for the model, folds and sampling.

    Returns
    -------
    RandomizedSearchCV
        Search over the SMOTE pipeline, refitted on weighted F1.
    """
    return RandomizedSearchCV(
        estimator=build_pipeline(
            X, default_estimators(seed)[name], sampler=make_smote(seed)
        ),
        param_distributions=search_spaces()[name],
        n_iter=n_iter,
        scoring=scorers(),
        refit=REFIT_METRIC,
        cv=cv_splitter(seed),
        n_jobs=-1,
        random_state=seed,
        return_train_score=True,
        error_score="raise",
    )


def _structure(estimator: object) -> object:
    """Return the steps and class names of a nested pipeline, without fitted values."""
    if hasattr(estimator, "steps"):
        return [(name, _structure(step)) for name, step in estimator.steps]
    if hasattr(estimator, "transformers"):
        return [
            (name, _structure(step), list(columns))
            for name, step, columns in estimator.transformers
        ]
    return type(estimator).__name__


def search_signature(search: RandomizedSearchCV | GridSearchCV) -> dict[str, object]:
    """Return the settings that decide a search's result, in comparable form.

    Frozen scipy distributions compare by identity, so each searched parameter is
    described by its text form instead. The preprocessing is compared by its steps
    and columns: the repr of the symlog transformer holds a memory address.

    Parameters
    ----------
    search : RandomizedSearchCV or GridSearchCV
        Fitted or unfitted search.

    Returns
    -------
    dict[str, object]
        Model and sampler settings, searched values, folds, scorers and seeds.
    """
    steps = search.estimator.named_steps
    space = getattr(search, "param_distributions", None) or search.param_grid
    return {
        "pipeline": _structure(search.estimator),
        "model": repr(steps["model"]),
        "resample": repr(steps.get("resample")),
        "space": {key: _describe_values(dist) for key, dist in sorted(space.items())},
        "n_iter": getattr(search, "n_iter", None),
        "scoring": {
            key: repr(scorer) for key, scorer in sorted(search.scoring.items())
        },
        "refit": search.refit,
        "cv": repr(search.cv),
        "random_state": getattr(search, "random_state", None),
    }


def run_search(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    n_iter: int = config.N_SEARCH_ITER,
    seed: int = config.SEED,
    search: RandomizedSearchCV | None = None,
) -> SearchRun:
    """Fit one randomized search inside the SMOTE pipeline, then time the best model.

    Inference time is the median of three passes over the training set, so the test
    set stays untouched.

    Parameters
    ----------
    name : str
        Algorithm name from `MODEL_NAMES`.
    X : pd.DataFrame
        Training features.
    y : pd.Series
        Training labels.
    n_iter : int
        Number of settings sampled when `search` is not given.
    seed : int
        Random state when `search` is not given.
    search : RandomizedSearchCV or None
        Unfitted search to run; by default `make_search(name, X, n_iter, seed)`.

    Returns
    -------
    SearchRun
        Fitted search and its timings.
    """
    if search is None:
        search = make_search(name, X, n_iter=n_iter, seed=seed)
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        search.fit(X, y)
    search_seconds = time.perf_counter() - start

    timings = []
    for _ in range(3):
        start = time.perf_counter()
        search.best_estimator_.predict(X)
        timings.append(time.perf_counter() - start)
    predict_ms = float(np.median(timings)) / len(X) * 1_000 * 1_000

    return SearchRun(
        name, search, search_seconds, float(search.refit_time_), predict_ms
    )


def data_fingerprint(X: pd.DataFrame, y: pd.Series | None = None) -> str:
    """Return a SHA-256 of the data a cached result was computed from.

    Keying on the shape of X alone would silently reuse stale results for different
    data of the same size. `hash_pandas_object` hashes values and index but not column
    names, so the names are added explicitly.
    """
    digest = hashlib.sha256()
    digest.update("\x1f".join(map(str, X.columns)).encode())
    digest.update(pd.util.hash_pandas_object(X, index=True).to_numpy().tobytes())
    if y is not None:
        digest.update(
            pd.util.hash_pandas_object(y.astype(str), index=True).to_numpy().tobytes()
        )
    return digest.hexdigest()


def _load_if_fresh(
    path: Path, X: pd.DataFrame, y: pd.Series | None = None
) -> dict | None:
    """Return the stored cache entry if computed from this data, else None."""
    if not path.exists():
        return None
    # joblib unpickles arbitrary objects: load only files this code wrote into the
    # local, git-ignored models/ folder, never a downloaded file.
    stored = joblib.load(path)
    fingerprint = data_fingerprint(X, y)
    # Entries written before fingerprints existed carry only the shape (the Colab
    # package ships such files): accept them on a shape match and add the fingerprint.
    if "fingerprint" in stored:
        return stored if stored["fingerprint"] == fingerprint else None
    if stored.get("shape") != X.shape:
        return None
    stored["fingerprint"] = fingerprint
    joblib.dump(stored, path)
    return stored


def _cache_path(name: str, n_iter: int, seed: int, tag: str = "") -> Path:
    slug = name.lower().replace(" ", "_")
    return (
        config.MODELS_DIR
        / f"{slug}_search_n{n_iter}_seed{seed}{'_' + tag if tag else ''}.joblib"
    )


def load_or_run_search(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    n_iter: int = config.N_SEARCH_ITER,
    seed: int = config.SEED,
    force: bool = False,
    tag: str = "",
    search: RandomizedSearchCV | None = None,
) -> SearchRun:
    """Return the cached search for these settings, or run and cache it.

    The cache key is the model, n_iter and seed, plus a fingerprint of the training
    data so that a cache built on other data is never reused. When `search` is given,
    a cached search with other settings is an error rather than a silent reuse.

    Parameters
    ----------
    name : str
        Algorithm name from `MODEL_NAMES`.
    X : pd.DataFrame
        Training features.
    y : pd.Series
        Training labels.
    n_iter : int
        Number of settings sampled.
    seed : int
        Random state.
    force : bool
        Recompute even if a fresh cache exists.
    tag : str
        Names a search on a different column set (for example "nofp"), so it does not
        overwrite the main cache.
    search : RandomizedSearchCV or None
        Unfitted search to run; by default `make_search(name, X, n_iter, seed)`.
        When given, its own n_iter and random_state name the cache file.

    Returns
    -------
    SearchRun
        Cached or newly computed search.

    Raises
    ------
    ValueError
        If the cached search was run with settings other than `search`.
    """
    if search is not None:
        n_iter, seed = search.n_iter, search.random_state
    path = _cache_path(name, n_iter, seed, tag)
    stored = None if force else _load_if_fresh(path, X, y)
    if stored is not None:
        run = stored["run"]
        if search is not None and search_signature(search) != search_signature(
            run.search
        ):
            raise ValueError(
                f"{name}: the cached search used other settings; "
                "rerun with NIDS_FORCE_RETRAIN=1"
            )
        return run
    run = run_search(name, X, y, n_iter=n_iter, seed=seed, search=search)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"shape": X.shape, "fingerprint": data_fingerprint(X, y), "run": run}, path
    )
    return run


def tree_grid() -> dict[str, list]:
    """Return the exhaustive grid for the Decision Tree.

    It covers the same ranges as the randomised space, as finite lists and with the
    SMOTE settings: 6 x 6 x 2 x 3 x 2 = 432 settings, i.e. 2,160 fits with 5-fold CV
    against 100 for the randomised search. Only the tree is cheap enough for this.
    """
    return {
        "model__max_depth": [None, 5, 10, 15, 20, 30],
        "model__min_samples_leaf": [1, 2, 5, 10, 20, 29],
        "model__criterion": ["gini", "entropy"],
        **_smote_space(),
    }


def load_or_run_grid_search(
    X: pd.DataFrame,
    y: pd.Series,
    seed: int = config.SEED,
    force: bool = False,
    search: GridSearchCV | None = None,
) -> tuple[GridSearchCV, float]:
    """Run GridSearchCV for the Decision Tree, or load it from the cache.

    Apart from the grid, everything matches `run_search`, so the two searches differ
    only in how they choose settings. When `search` is given, a cached grid search
    with other settings is an error rather than a silent reuse.

    Parameters
    ----------
    X : pd.DataFrame
        Training features.
    y : pd.Series
        Training labels.
    seed : int
        Random state.
    force : bool
        Recompute even if a fresh cache exists.
    search : GridSearchCV or None
        Unfitted grid search to run; by default the grid of `tree_grid()`.

    Returns
    -------
    tuple[GridSearchCV, float]
        Fitted search and its wall-clock seconds.

    Raises
    ------
    ValueError
        If the cached grid search was run with settings other than `search`.
    """
    path = config.MODELS_DIR / f"decision_tree_grid_seed{seed}.joblib"
    stored = None if force else _load_if_fresh(path, X, y)
    if stored is not None:
        if search is not None and search_signature(search) != search_signature(
            stored["search"]
        ):
            raise ValueError(
                "Decision Tree grid: the cached search used other settings; "
                "rerun with NIDS_FORCE_RETRAIN=1"
            )
        return stored["search"], stored["seconds"]
    if search is None:
        search = GridSearchCV(
            estimator=build_pipeline(
                X, default_estimators(seed)[TREE], sampler=make_smote(seed)
            ),
            param_grid=tree_grid(),
            scoring=scorers(),
            refit=REFIT_METRIC,
            cv=cv_splitter(seed),
            n_jobs=-1,
            return_train_score=True,
            error_score="raise",
        )
    start = time.perf_counter()
    search.fit(X, y)
    seconds = time.perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "shape": X.shape,
            "fingerprint": data_fingerprint(X, y),
            "search": search,
            "seconds": seconds,
        },
        path,
    )
    return search, seconds


def cached(name: str, compute, X: pd.DataFrame, force: bool = False):
    """Return the cached result of an expensive analysis, computing it if needed.

    The cache file is named by `name` and keyed by a fingerprint of the training
    features, like the searches. `NIDS_FORCE_RETRAIN=1` rebuilds it.

    Parameters
    ----------
    name : str
        Cache file name, without extension.
    compute : callable
        Zero-argument function that computes the result.
    X : pd.DataFrame
        Training features, used for the fingerprint.
    force : bool
        Recompute even if a fresh cache exists.

    Returns
    -------
    object
        The result of `compute`, from the cache if fresh.
    """
    import os

    path = config.MODELS_DIR / f"{name}.joblib"
    force = force or os.environ.get("NIDS_FORCE_RETRAIN") == "1"
    stored = None if force else _load_if_fresh(path, X)
    if stored is not None:
        return stored["result"]
    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"shape": X.shape, "fingerprint": data_fingerprint(X), "result": result}, path
    )
    return result


def best_cv_summary(run: SearchRun) -> pd.DataFrame:
    """Return mean and standard deviation of every metric for the selected setting.

    The gap between validation and training scores shows how much a model over-fits.
    """
    results, best = run.search.cv_results_, run.search.best_index_
    rows = {}
    for metric in scorers():
        rows[metric] = {
            "validation_mean": results[f"mean_test_{metric}"][best],
            "validation_std": results[f"std_test_{metric}"][best],
            "train_mean": results[f"mean_train_{metric}"][best],
            "train_std": results[f"std_train_{metric}"][best],
        }
    return pd.DataFrame(rows).T


def fold_scores(run: SearchRun, metric: str) -> np.ndarray:
    """Return the per-fold validation scores of the selected setting for one metric."""
    results, best = run.search.cv_results_, run.search.best_index_
    return np.array(
        [results[f"split{k}_test_{metric}"][best] for k in range(config.CV_FOLDS)]
    )


def out_of_fold_predictions(
    run: SearchRun,
    X: pd.DataFrame,
    y: pd.Series,
) -> np.ndarray:
    """Predict every training flow with a model that did not see it.

    A confusion matrix on these predictions is not inflated by memorised rows.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model, folds = clone(run.search.best_estimator_), cv_splitter()
        return cross_val_predict(model, X, y, cv=folds, n_jobs=-1)
