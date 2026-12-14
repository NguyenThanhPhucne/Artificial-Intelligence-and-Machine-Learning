"""Tests for the command-line predictor that labels a new CICFlowMeter CSV."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nids import data, predict

CLASSES = {"Benign", "FTP-BruteForce", "SSH-Bruteforce"}


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = (
        tmp_path_factory.mktemp("models") / "final_decision_tree_no_fingerprint.joblib"
    )
    mp = pytest.MonkeyPatch()
    mp.setattr(predict, "FINAL_MODEL_PATH", path)
    fitted = predict.load_or_fit_final_model()
    yield fitted
    mp.undo()


def _rows(n: int = 20) -> pd.DataFrame:
    rows = data.load_sample().sample(n=n, random_state=0).reset_index(drop=True)
    rows["Label"] = rows["Label"].astype(str)
    return rows


def test_predict_csv_returns_label_per_kept_row(tmp_path, model):
    path = tmp_path / "flows.csv"
    _rows().to_csv(path, index=False)
    predictions, dropped = predict.predict_csv(path, model=model)
    assert len(predictions) == 20 and dropped == 0
    assert set(predictions["predicted_label"]) <= CLASSES


def test_predict_works_without_label_column(tmp_path, model):
    path = tmp_path / "flows.csv"
    _rows(5).drop(columns="Label").to_csv(path, index=False)
    predictions, _ = predict.predict_csv(path, model=model)
    assert len(predictions) == 5


def test_predict_reports_dropped_rows(tmp_path, model):
    rows = _rows()
    rows.loc[0, "Flow Byts/s"] = np.inf
    rows.loc[1, "Flow Duration"] = -5.0
    path = tmp_path / "flows.csv"
    rows.to_csv(path, index=False)
    predictions, dropped = predict.predict_csv(path, model=model)
    assert dropped == 2
    assert len(predictions) == 18
    # Row numbers refer to the input file.
    assert set(predictions["row"]) == set(range(2, 20))


def test_predict_missing_column_message(tmp_path, model):
    path = tmp_path / "flows.csv"
    _rows(5).drop(columns="Flow Duration").to_csv(path, index=False)
    with pytest.raises(ValueError, match="Flow Duration"):
        predict.predict_csv(path, model=model)


def test_served_model_never_sees_the_attacking_hosts_tcp_settings(model):
    # The predictor must serve the tree re-tuned without these columns.
    from nids import evaluation

    assert not set(evaluation.HOST_FINGERPRINT_COLS) & set(model.feature_names_in_)


def test_a_saved_model_that_uses_the_tcp_settings_is_refused(tmp_path, monkeypatch):
    # An old model file trained with the attackers' TCP settings must not be served
    # silently.
    import joblib
    from sklearn.tree import DecisionTreeClassifier

    from nids import evaluation

    columns = [*evaluation.HOST_FINGERPRINT_COLS, "Flow Duration"]
    X = pd.DataFrame(np.arange(4 * len(columns)).reshape(4, -1), columns=columns)
    path = tmp_path / "final_decision_tree_no_fingerprint.joblib"
    joblib.dump(
        DecisionTreeClassifier().fit(
            X, ["Benign", "Benign", "SSH-Bruteforce", "SSH-Bruteforce"]
        ),
        path,
    )
    monkeypatch.setattr(predict, "FINAL_MODEL_PATH", path)
    with pytest.raises(ValueError, match="TCP"):
        predict.load_or_fit_final_model()
