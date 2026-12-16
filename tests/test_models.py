"""Tests for the model definitions: search spaces, SMOTE constraints and scorers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rv_continuous, rv_discrete
from sklearn.base import BaseEstimator, ClassifierMixin

from nids import config, data, features, models


def _toy_flows(n: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {
            "Dst Port": rng.choice([21.0, 22.0, 80.0], n),
            "Protocol": rng.choice([6.0, 17.0], n),
            "Timestamp": ["14/02/2018 10:00:00"] * n,
            "Flow Duration": rng.exponential(1e5, n),
            "Init Fwd Win Byts": rng.choice([-1.0, 8192.0, 26883.0], n),
        }
    )


def _sample_value(dist):
    if isinstance(dist, list):
        return dist[-1]
    return dist.rvs(random_state=0)


@pytest.mark.parametrize("name", models.ALL_MODEL_NAMES)
def test_every_search_parameter_exists_on_the_pipeline(name):
    flows = _toy_flows()
    pipeline = features.build_pipeline(
        flows, models.default_estimators()[name], sampler=models.make_smote()
    )
    params = {
        key: _sample_value(dist) for key, dist in models.search_spaces()[name].items()
    }
    pipeline.set_params(**params)  # raises ValueError if any key is misspelled


def test_smote_neighbours_fit_inside_the_smallest_fold():
    if not config.SPLIT_PARQUET.exists():
        pytest.skip("run notebook 02 first")
    split = data.load_split(data.load_sample())
    ftp_per_training_fold = [
        int((split.y_train.iloc[train] == models.MINORITY_CLASS).sum())
        for train, _ in models.cv_splitter().split(split.X_train, split.y_train)
    ]
    largest_k = max(models.search_spaces()[models.FOREST]["resample__k_neighbors"])
    assert largest_k < min(ftp_per_training_fold)
    smallest_target = min(
        next(iter(s.values()))
        for s in models.search_spaces()[models.FOREST]["resample__sampling_strategy"]
    )
    assert smallest_target > max(ftp_per_training_fold), (
        "SMOTE target must exceed the real FTP count"
    )


def test_ftp_recall_scorer_ignores_other_classes():
    scorer = models.scorers()["recall_ftp"]

    class Echo(ClassifierMixin, BaseEstimator):
        """A stand-in classifier that returns its input, so predictions are exact."""

        classes_ = np.array(["Benign", "FTP-BruteForce", "SSH-Bruteforce"])

        def predict(self, X):
            return np.asarray(X)

    y_true = np.array(["FTP-BruteForce", "FTP-BruteForce", "Benign", "Benign"])
    y_pred = np.array(["FTP-BruteForce", "Benign", "SSH-Bruteforce", "SSH-Bruteforce"])
    assert scorer(Echo(), y_pred, y_true) == pytest.approx(0.5)


def test_search_distributions_are_valid():
    for space in models.search_spaces().values():
        for dist in space.values():
            assert isinstance(dist, list) or hasattr(dist, "rvs")
            if not isinstance(dist, list):
                assert isinstance(dist.dist, (rv_continuous, rv_discrete))


def test_knn_neighbourhood_stays_below_the_real_ftp_count_of_a_fold():
    # An FTP flow can only win a k-NN vote if most of its k neighbours are FTP; without
    # SMOTE (the "no resampling" ablation) a training fold has only ~30 real FTP flows
    # to supply them.
    if not config.SPLIT_PARQUET.exists():
        pytest.skip("run notebook 02 first")
    split = data.load_split(data.load_sample())
    ftp_per_training_fold = [
        int((split.y_train.iloc[train] == models.MINORITY_CLASS).sum())
        for train, _ in models.cv_splitter().split(split.X_train, split.y_train)
    ]
    largest_k = max(models.search_spaces()[models.KNN]["model__n_neighbors"])
    assert largest_k < min(ftp_per_training_fold)


def test_class_weight_variant_only_for_models_that_support_it():
    assert models.supports_class_weight(models.TREE)
    assert models.supports_class_weight(models.SVM)
    assert models.supports_class_weight(models.BOOSTING)
    assert not models.supports_class_weight(models.KNN)
    assert not models.supports_class_weight(models.NAIVE_BAYES)


def test_every_algorithm_has_a_baseline_and_a_search_space():
    assert set(models.default_estimators()) == set(models.ALL_MODEL_NAMES)
    assert set(models.search_spaces()) == set(models.ALL_MODEL_NAMES)
    assert len(models.ALL_MODEL_NAMES) == len(set(models.ALL_MODEL_NAMES)) == 7


def test_only_the_seven_selected_algorithms_are_compared():
    assert "Multi-layer Perceptron" not in models.ALL_MODEL_NAMES
    assert not hasattr(models, "MLP")


def test_svm_search_leaves_gamma_at_its_default():
    assert "model__gamma" not in models.search_spaces()[models.SVM]


@pytest.mark.parametrize("name", [models.SVM, models.BOOSTING])
def test_new_algorithms_fit_and_predict_inside_the_smote_pipeline(name):
    # A small end-to-end fit catches parameter combinations that the estimator
    # rejects only at fit time.
    flows = _toy_flows(120)
    labels = np.array(
        ["Benign"] * 80 + ["SSH-Bruteforce"] * 30 + ["FTP-BruteForce"] * 10
    )
    pipe = features.build_pipeline(
        flows, models.default_estimators()[name], sampler=models.make_smote()
    )
    pipe.set_params(
        resample__sampling_strategy={models.MINORITY_CLASS: 40}, resample__k_neighbors=3
    )
    pipe.fit(flows, labels)
    assert set(pipe.predict(flows)) <= set(labels)


def test_tomek_links_remove_only_majority_rows_and_only_during_fit():
    from imblearn.under_sampling import TomekLinks

    rng = np.random.default_rng(0)
    # Two overlapping classes, so some cross-class nearest-neighbour pairs (Tomek
    # links) must exist.
    X = np.vstack([rng.normal(0, 1, (200, 2)), rng.normal(1, 1, (20, 2))])
    y = np.array(["Benign"] * 200 + ["FTP-BruteForce"] * 20)
    X_res, y_res = TomekLinks(sampling_strategy="auto").fit_resample(X, y)
    assert (y_res == "FTP-BruteForce").sum() == 20  # minority rows are never removed
    assert (y_res == "Benign").sum() < 200  # some majority rows on the boundary are
    flows = _toy_flows(120)
    labels = np.array(["a"] * 100 + ["b"] * 20)
    pipe = features.build_pipeline(
        flows, models.default_estimators()[models.NAIVE_BAYES], sampler=TomekLinks()
    )
    pipe.fit(flows, labels)
    assert len(pipe.predict(flows)) == len(flows)


def test_dummy_baselines_show_why_accuracy_misleads():
    # 600 flows at 85 / 14 / 1%: six FTP flows, so each of the five validation folds
    # holds at least one.
    rng = np.random.default_rng(3)
    y = pd.Series(
        ["Benign"] * 510 + ["SSH-Bruteforce"] * 84 + [models.MINORITY_CLASS] * 6
    )
    X = pd.DataFrame({"Flow Duration": rng.exponential(1e5, len(y))})
    table = models.dummy_baselines(X, y)
    assert list(table.index) == ["most_frequent", "stratified"]
    majority = table.loc["most_frequent"]
    assert majority["test_recall_ftp_mean"] == 0
    assert majority["test_accuracy_mean"] == pytest.approx(0.85, abs=0.005)
    assert majority["test_f1_macro_mean"] < 0.4
    assert table.loc["stratified", "test_f1_macro_mean"] < 0.5
    assert "test_f1_macro_std" in table.columns


def test_data_fingerprint_changes_with_values_columns_and_labels():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    y = pd.Series(["x", "y", "x"])
    base = models.data_fingerprint(X, y)
    assert base == models.data_fingerprint(X.copy(), y.copy())
    # Same shape, other values.
    assert base != models.data_fingerprint(X.assign(a=[1.0, 2.0, 4.0]), y)
    # Same values, other column name.
    assert base != models.data_fingerprint(X.rename(columns={"b": "c"}), y)
    # Other labels.
    assert base != models.data_fingerprint(X, pd.Series(["x", "x", "y"]))


def test_cached_recomputes_when_the_data_changes_but_the_shape_does_not(
    tmp_path, monkeypatch
):
    import joblib

    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    X1 = pd.DataFrame({"a": [1.0, 2.0]})
    X2 = pd.DataFrame({"a": [5.0, 6.0]})
    calls = []
    assert models.cached("toy", lambda: calls.append(1) or "first", X1) == "first"
    # Cache hit.
    assert models.cached("toy", lambda: calls.append(1) or "again", X1) == "first"
    # Same shape, new data.
    assert models.cached("toy", lambda: calls.append(1) or "second", X2) == "second"
    assert len(calls) == 2
    # A cache written before fingerprints existed is accepted on shape and upgraded,
    # not recomputed.
    joblib.dump({"shape": X1.shape, "result": "old"}, tmp_path / "legacy.joblib")
    assert models.cached("legacy", lambda: "recomputed", X1) == "old"
    assert joblib.load(tmp_path / "legacy.joblib")[
        "fingerprint"
    ] == models.data_fingerprint(X1)


def test_make_search_uses_the_shared_folds_scorers_and_refit_metric():
    flows = _toy_flows()
    search = models.make_search(models.TREE, flows)
    assert search.n_iter == config.N_SEARCH_ITER
    assert search.refit == models.REFIT_METRIC
    assert search.random_state == config.SEED
    assert repr(search.cv) == repr(models.cv_splitter())
    assert set(search.scoring) == set(models.scorers())
    assert set(search.param_distributions) == set(models.search_spaces()[models.TREE])
    assert not hasattr(search, "best_estimator_")


def test_search_signature_matches_equal_searches_and_spots_changes():
    flows = _toy_flows()
    base = models.search_signature(models.make_search(models.TREE, flows))
    # Built twice, the frozen scipy distributions differ as objects but not in value.
    assert base == models.search_signature(models.make_search(models.TREE, flows))
    assert base != models.search_signature(
        models.make_search(models.TREE, flows, n_iter=5)
    )
    assert base != models.search_signature(
        models.make_search(models.TREE, flows, seed=0)
    )
    assert base != models.search_signature(models.make_search(models.FOREST, flows))


def test_load_or_run_search_refuses_a_cache_built_with_other_settings(
    tmp_path, monkeypatch
):
    import joblib

    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    flows = _toy_flows()
    y = pd.Series(["Benign"] * len(flows))
    stored_search = models.make_search(models.TREE, flows)
    run = models.SearchRun(models.TREE, stored_search, 1.0, 0.1, 0.01)
    joblib.dump(
        {"fingerprint": models.data_fingerprint(flows, y), "run": run},
        models._cache_path(models.TREE, config.N_SEARCH_ITER, config.SEED),
    )
    same = models.make_search(models.TREE, flows)
    assert models.load_or_run_search(models.TREE, flows, y, search=same) is not None
    # Same n_iter and seed, so the same cache file, but another refit metric
    other = models.make_search(models.TREE, flows).set_params(refit="f1_macro")
    with pytest.raises(ValueError, match="settings"):
        models.load_or_run_search(models.TREE, flows, y, search=other)


def test_grid_search_cache_is_checked_against_the_notebook_grid(tmp_path, monkeypatch):
    import joblib
    from sklearn.model_selection import GridSearchCV

    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    flows = _toy_flows()
    y = pd.Series(["Benign"] * len(flows))
    pipeline = features.build_pipeline(
        flows, models.default_estimators()[models.TREE], sampler=models.make_smote()
    )

    def grid(leaves):
        return GridSearchCV(
            pipeline,
            {**models.tree_grid(), "model__min_samples_leaf": leaves},
            scoring=models.scorers(),
            refit=models.REFIT_METRIC,
            cv=models.cv_splitter(),
        )

    joblib.dump(
        {
            "fingerprint": models.data_fingerprint(flows, y),
            "search": grid([1, 2]),
            "seconds": 3.0,
        },
        tmp_path / f"decision_tree_grid_seed{config.SEED}.joblib",
    )
    assert models.load_or_run_grid_search(flows, y, search=grid([1, 2]))[1] == 3.0
    with pytest.raises(ValueError, match="settings"):
        models.load_or_run_grid_search(flows, y, search=grid([1, 5]))


def test_search_signature_spots_preprocessing_and_scorer_changes():
    from sklearn.metrics import make_scorer, recall_score

    flows = _toy_flows()
    search = models.make_search(models.TREE, flows)
    base = models.search_signature(search)
    with_port = features.build_pipeline(
        flows,
        models.default_estimators()[models.TREE],
        sampler=models.make_smote(),
        include_dst_port=True,
    )
    assert base != models.search_signature(
        models.make_search(models.TREE, flows).set_params(estimator=with_port)
    )
    other_recall = make_scorer(
        recall_score, labels=["Benign"], average="macro", zero_division=0
    )
    assert base != models.search_signature(
        models.make_search(models.TREE, flows).set_params(
            scoring={**models.scorers(), "recall_ftp": other_recall}
        )
    )


def test_cache_file_follows_the_n_iter_and_seed_of_the_given_search(
    tmp_path, monkeypatch
):
    import joblib

    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    flows = _toy_flows()
    y = pd.Series(["Benign"] * len(flows))
    search = models.make_search(models.TREE, flows, n_iter=5, seed=7)
    joblib.dump(
        {
            "fingerprint": models.data_fingerprint(flows, y),
            "run": models.SearchRun(models.TREE, search, 1.0, 0.1, 0.01),
        },
        models._cache_path(models.TREE, 5, 7),
    )
    run = models.load_or_run_search(models.TREE, flows, y, search=search)
    assert run.search.n_iter == 5
