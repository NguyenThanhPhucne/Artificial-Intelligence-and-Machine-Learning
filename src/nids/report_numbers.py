"""A single store of the formatted numbers that the report quotes.

Each notebook records the values its copy-ready text uses, already formatted as the
report shows them (for example "0.9953 ± 0.0089" or "1,179"). The report builder only
substitutes these strings into {{n:key}} placeholders, so a number in the report is
always the number the code produced.
"""

from __future__ import annotations

import json
from collections.abc import Iterable

from . import config

NUMBERS_JSON = config.REPORTS_DIR / "numbers.json"


def load() -> dict[str, str]:
    """Return every recorded value, or an empty dict before any notebook has run.

    Returns
    -------
    dict[str, str]
        Formatted values by key.
    """
    if not NUMBERS_JSON.exists():
        return {}
    return json.loads(NUMBERS_JSON.read_text())


def record(**values: str | int | float) -> dict[str, str]:
    """Merge `values` into the store, overwriting existing keys, keys kept sorted.

    Floats with more than four decimals are refused: such a value has not been
    formatted for the reader, and printing 0.123456789 in a report would be an error.

    Parameters
    ----------
    **values : str or int or float
        Values to record, by key.

    Returns
    -------
    dict[str, str]
        The values just recorded, as strings.

    Raises
    ------
    ValueError
        If a float has more than four decimals.
    """
    for key, value in values.items():
        if isinstance(value, float) and round(value, 4) != value:
            raise ValueError(f"Format {key} before recording it (got {value!r})")
    stored = load()
    stored.update({key: str(value) for key, value in values.items()})
    NUMBERS_JSON.parent.mkdir(parents=True, exist_ok=True)
    NUMBERS_JSON.write_text(
        json.dumps(dict(sorted(stored.items())), indent=1, ensure_ascii=False) + "\n"
    )
    # Returned so the notebook cell that records the values also displays them.
    return {key: str(value) for key, value in values.items()}


def english_list(names: Iterable[str]) -> str:
    """Join names as "A", "A and B" or "A, B and C"; an empty string for none.

    Parameters
    ----------
    names : Iterable[str]
        Names to join, in order.

    Returns
    -------
    str
        The joined text.
    """
    names = list(names)
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]
