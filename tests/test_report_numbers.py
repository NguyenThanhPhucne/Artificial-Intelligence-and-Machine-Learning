"""Tests for the numbers the report quotes, built from the saved result tables."""

from __future__ import annotations

import json
import shutil

import pandas as pd
import pytest

from nids import config, evaluation, report_numbers

needs_tables = pytest.mark.skipif(
    not (config.TABLES_DIR / "5_6_cv_seed_stability.csv").exists(),
    reason="run the four notebooks first",
)


@needs_tables
def test_build_reproduces_the_stored_numbers():
    # numbers.json is written by this module only, so a rebuild from the same
    # tables must give back every stored value unchanged.
    stored = report_numbers.load()
    assert report_numbers.build() == stored
    assert len(stored) >= 200


@needs_tables
def test_build_returns_formatted_text_only():
    # The report pastes each value as it is, so nothing may stay a raw float.
    numbers = report_numbers.build()
    assert all(isinstance(value, str) and value for value in numbers.values())
    assert list(numbers) == sorted(numbers)


@needs_tables
def test_build_stops_when_a_report_claim_no_longer_holds(tmp_path):
    # Section 5 states that the tree always stays within 0.01 of the leader across
    # fold seeds; a table that contradicts it must stop the build.
    tables = tmp_path / "tables"
    shutil.copytree(config.TABLES_DIR, tables)
    path = tables / "5_6_cv_seed_stability.csv"
    seeds = pd.read_csv(path)
    seeds.loc[0, "tree gap to leader"] = 0.02
    seeds.to_csv(path, index=False)
    with pytest.raises(ValueError, match="within 0.01"):
        report_numbers.build(tables)


@needs_tables
@pytest.mark.parametrize(
    ("table", "change"),
    [
        ("5_7_model_choice", lambda t: t.replace("k-Nearest Neighbours", "Other")),
        ("5_5_nofp_selection", lambda t: t.assign(selected=~t["selected"])),
    ],
    ids=["main rule", "without TCP settings"],
)
def test_build_stops_when_the_rule_disagrees_with_the_notebook(tmp_path, table, change):
    # The rules are re-applied to rounded scores; a different choice from the one
    # the notebook made must stop the build instead of changing the report.
    tables = tmp_path / "tables"
    shutil.copytree(config.TABLES_DIR, tables)
    path = tables / f"{table}.csv"
    change(pd.read_csv(path)).to_csv(path, index=False)
    with pytest.raises(ValueError, match="notebook"):
        report_numbers.build(tables)


def test_write_sorts_keys_and_load_reads_them_back(tmp_path, monkeypatch):
    path = tmp_path / "numbers.json"
    monkeypatch.setattr(report_numbers, "NUMBERS_JSON", path)
    report_numbers.write({"b": "2,345", "a": "1"}, path)
    assert report_numbers.load() == {"a": "1", "b": "2,345"}
    # Sorted keys keep the diff of the file readable.
    assert list(json.loads(path.read_text())) == ["a", "b"]


def test_load_returns_nothing_before_the_first_build(tmp_path, monkeypatch):
    monkeypatch.setattr(report_numbers, "NUMBERS_JSON", tmp_path / "missing.json")
    assert report_numbers.load() == {}


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        ([], ""),
        (["Decision Tree"], "Decision Tree"),
        (["Decision Tree", "Random Forest"], "Decision Tree and Random Forest"),
        (iter(["A", "B", "C"]), "A, B and C"),
    ],
)
def test_english_list_joins_names_as_the_report_writes_them(names, expected):
    assert evaluation.english_list(names) == expected
