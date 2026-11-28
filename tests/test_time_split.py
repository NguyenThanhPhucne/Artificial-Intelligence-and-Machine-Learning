"""Time-ordered split (Step 6 g): errors split into false alarms, alarms inside the SSH window and missed attacks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nids import config, evaluation


class _Fixed:
    """A stand-in model that returns predictions I choose, so the counts can be checked by hand."""

    def __init__(self, predictions):
        self.predictions = np.asarray(predictions, dtype=object)

    def predict(self, X):
        return self.predictions


def test_time_split_row_counts_false_alarms_in_the_attack_window_and_misses():
    X = pd.DataFrame(
        {
            config.TIMESTAMP_COL: [
                "14/02/2018 09:00:00",  # benign, morning, flagged -> false alarm outside the window
                "14/02/2018 02:30:00",  # benign, 14:30, flagged -> false alarm inside the window
                "14/02/2018 02:45:00",  # benign, correct
                "14/02/2018 03:00:00",  # SSH, missed
                "14/02/2018 03:10:00",  # SSH, found
            ]
        }
    )
    y = pd.Series(["Benign", "Benign", "Benign", "SSH-Bruteforce", "SSH-Bruteforce"])
    model = _Fixed(["SSH-Bruteforce", "SSH-Bruteforce", "Benign", "Benign", "SSH-Bruteforce"])
    row = evaluation.time_split_row(model, X, y, window=(14 * 3600, 15 * 3600 + 31 * 60))
    assert row["errors"] == 3
    assert row["false alarms"] == 2 and row["false alarms in SSH window"] == 1
    assert row["missed attacks"] == 1 and row["attack recall min"] == 0.5
