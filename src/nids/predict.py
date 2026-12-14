"""Label a new CICFlowMeter CSV with the recommended Decision Tree model.

The row-wise cleaning of the data module (non-finite and impossible negative values
are dropped and counted) is applied first, then the fitted pipeline, which already
contains every learned pre-processing step. The model never sees the window sizes or
`Fwd Seg Size Min`: with them, the tree's alarms on a new day came from recognising
the attacking machines rather than the attacks.

Usage:  uv run python -m nids.predict path/to/flows.csv [--out predictions.csv]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import BaseEstimator

from . import config, data, evaluation, models

FINAL_MODEL_PATH = config.MODELS_DIR / "final_decision_tree_no_fingerprint.joblib"


def load_or_fit_final_model() -> BaseEstimator:
    """Return the recommended Decision Tree, fitted without the host fingerprint.

    Notebook 04 saves this model. If the file is missing (for example in a fresh clone,
    because models/ is not in the repository), it is rebuilt the same way: the Decision
    Tree configuration with the best cross-validated macro F1 from the cached or re-run
    search without the fingerprint columns (about 20 seconds), refitted on the 60,000
    training flows. Only a file written by this function or notebook 04 into the local
    models/ folder should be loaded, because joblib files can execute code.

    Returns
    -------
    BaseEstimator
        Fitted pipeline whose input has no host-fingerprint columns.

    Raises
    ------
    ValueError
        If the loaded model still uses the fingerprint columns.
    """
    if FINAL_MODEL_PATH.exists():
        model = joblib.load(FINAL_MODEL_PATH)
    else:
        split = data.load_split(data.load_sample())
        X_train = split.X_train.drop(columns=evaluation.HOST_FINGERPRINT_COLS)
        run = models.load_or_run_search(models.TREE, X_train, split.y_train, tag="nofp")
        pipeline, _, _ = evaluation.selected_pipeline(run, "f1_macro")
        model, _ = evaluation.fit_timed(pipeline, X_train, split.y_train)
        FINAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, FINAL_MODEL_PATH)
    if set(evaluation.HOST_FINGERPRINT_COLS) & set(model.feature_names_in_):
        raise ValueError(
            f"{FINAL_MODEL_PATH.name} uses the attacking hosts' TCP settings; "
            "rebuild it"
        )
    return model


def predict_csv(
    path: Path, model: BaseEstimator | None = None
) -> tuple[pd.DataFrame, int]:
    """Predict a label for every usable row of a CICFlowMeter CSV.

    A Label column is optional: if present it is ignored, so a labelled test file can
    be scored too. A missing feature column is an error rather than a silent default,
    because inventing a value for a flow statistic would change the prediction.

    Parameters
    ----------
    path : Path
        CSV with the CICFlowMeter columns.
    model : BaseEstimator or None
        Fitted model; defaults to `load_or_fit_final_model()`.

    Returns
    -------
    tuple[pd.DataFrame, int]
        Frame with the row number in the file and the predicted label, and the number
        of rows dropped by cleaning.
    """
    model = load_or_fit_final_model() if model is None else model
    frame = pd.concat(data.read_raw_in_chunks(Path(path)))
    expected = list(model.feature_names_in_)
    missing = [c for c in expected if c not in frame.columns]
    if missing:
        raise ValueError(
            f"The file is missing columns the model needs: {', '.join(missing)}"
        )
    if config.LABEL_COL not in frame.columns:
        frame[config.LABEL_COL] = "unknown"  # clean_chunk counts removals per label
    kept = data.clean_chunk(frame).kept
    predicted = model.predict(kept[expected])
    return pd.DataFrame({"row": kept.index, "predicted_label": predicted}), len(
        frame
    ) - len(kept)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Label CICFlowMeter flows as Benign, FTP or SSH brute force."
    )
    parser.add_argument(
        "csv", type=Path, help="CSV with the CSE-CIC-IDS2018 CICFlowMeter columns"
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="where to write row,predicted_label"
    )
    args = parser.parse_args()
    predictions, dropped = predict_csv(args.csv)
    print(
        f"Scored {len(predictions):,} flows; "
        f"dropped {dropped:,} rows with non-finite or impossible values."
    )
    print(predictions["predicted_label"].value_counts().to_string())
    if args.out is not None:
        predictions.to_csv(args.out, index=False)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
