"""Numbers the report quotes, computed from the result tables the notebooks save.

The notebooks save their results as tables in reports/tables/. `build` reads those
tables and returns each value formatted as the report shows it (for example
"0.9953 ± 0.0089" or "1,179"), so every number in the report can be traced to a
table. Run ``python -m nids.report_numbers`` after the four notebooks to write
reports/numbers.json.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, evaluation, models
from .evaluation import english_list

NUMBERS_JSON = config.REPORTS_DIR / "numbers.json"
BENIGN, FTP, SSH = "Benign", "FTP-BruteForce", "SSH-Bruteforce"
CLASSES = (BENIGN, FTP, SSH)
GOLDENEYE, SLOWLORIS = "DoS attacks-GoldenEye", "DoS attacks-Slowloris"
WINDOW_TRAIT = "Init Fwd Win Byts == 26,883"
# The settings table lists only values that differ from the project's estimator
KNN_DEFAULT_K = models.default_estimators()[models.KNN].n_neighbors
SSH_MODAL_TRAIT = "SSH at the modal Fwd Pkt Len Max"
# Reads one table of reports/tables/ by name, passing keyword arguments to read_csv
Reader = Callable[..., pd.DataFrame]


def load() -> dict[str, str]:
    """Return the stored values, or an empty dict before the first build."""
    if not NUMBERS_JSON.exists():
        return {}
    return json.loads(NUMBERS_JSON.read_text())


def _pct(value: float, digits: int = 1) -> str:
    """Format a share as a percentage with `digits` decimals."""
    return f"{value:.{digits}%}"


def _reader(folder: Path) -> Reader:
    """Return a function that reads one CSV table of `folder` by name."""

    def read(name: str, **kwargs) -> pd.DataFrame:
        return pd.read_csv(folder / f"{name}.csv", **kwargs)

    return read


def _data_preparation(read: Reader) -> dict[str, str]:
    """Counts from cleaning, de-duplication and sampling (notebook 01)."""
    stages = read("3_3_cleaning_stages", index_col=0)

    def stage(number: int) -> pd.Series:
        return stages.loc[[s for s in stages.index if s.startswith(f"{number}.")][0]]

    raw, nonfinite, negative = stage(1), stage(2), stage(3)
    after, duplicates, unique, sample = stage(4), stage(5), stage(7), stage(8)
    conflicts = read("3_3_contradictory_labels").iloc[0]
    return {
        "raw_rows": f"{raw['Total']:,}",
        "raw_benign": f"{raw[BENIGN]:,}",
        "raw_ftp": f"{raw[FTP]:,}",
        "raw_ssh": f"{raw[SSH]:,}",
        "nonfinite_removed": f"{int(nonfinite['Total']):,}",
        "negative_removed": f"{int(negative['Total']):,}",
        "duplicates_removed": f"{int(duplicates['Total']):,}",
        "duplicates_share": f"{duplicates['Total'] / after['Total']:.1%}",
        "ftp_repeat_share": f"{1 - unique[FTP] / raw[FTP]:.2%}",
        "unique_ftp": f"{unique[FTP]}",
        "unique_ssh": f"{unique[SSH]:,}",
        "unique_benign": f"{unique[BENIGN]:,}",
        "unique_total": f"{unique['Total']:,}",
        "conflicting_vectors": f"{conflicts['contradictory vectors']}",
        "conflicting_rows": f"{conflicts['rows removed']}",
        "sample_size": f"{config.SAMPLE_SIZE:,}",
        "sample_benign": f"{sample[BENIGN]:,}",
        "sample_ftp": f"{sample[FTP]}",
        "sample_ssh": f"{sample[SSH]:,}",
    }


def _exploration(read: Reader) -> dict[str, str]:
    """Split counts and EDA findings (notebook 02)."""
    split = read("2_2_split_counts", index_col=0)
    train, test, train_pct = split["train"], split["test"], split["train %"]
    stats = read("2_3_2_descriptive_statistics", index_col=0)
    pairs = read("2_3_3_pairwise_correlations")
    c70 = read("2_3_3_correlation_methods", index_col=0).loc[0.7]
    redundant = read("2_3_3_redundant_pairs")
    heatmap_n = len(read("2_3_3_variance_ranking"))
    mi = read("2_3_4_mutual_information", index_col=0).iloc[:, 0]
    traits = read("2_3_4_attack_traits").set_index(["trait", "class"])["percent"]
    protocol = read("2_3_4_protocol_by_class", index_col=0)
    shapes = read("2_3_4_flow_shapes", index_col=0)
    ftp_pattern = read("2_3_4_ftp_packet_pattern", index_col=0)
    outliers = read("2_3_4_outlier_share", index_col=0)
    ports = read("2_3_5_port_profile")
    benign_ports = read("2_3_5_benign_on_ports_21_22", index_col=0).iloc[:, 0]

    shares = train[list(CLASSES)] / train[list(CLASSES)].sum()
    entropy = float(-(shares * np.log(shares)).sum())
    gap_raw = pairs["spearman"].abs() - pairs["pearson_raw"].abs()
    gap_symlog = pairs["spearman"].abs() - pairs["pearson_symlog"].abs()

    def port_share(cls: str) -> float:
        return ports.loc[ports["class"] == cls, "percent_of_class"].iloc[0]

    return {
        "train_rows": f"{train[list(CLASSES)].sum():,}",
        "test_rows": f"{test[list(CLASSES)].sum():,}",
        "train_benign": f"{train[BENIGN]:,}",
        "train_ftp": f"{train[FTP]}",
        "train_ssh": f"{train[SSH]:,}",
        "test_benign": f"{test[BENIGN]:,}",
        "test_ftp": f"{test[FTP]}",
        "test_ssh": f"{test[SSH]:,}",
        "train_ftp_pct": f"{train_pct[FTP]:.2f}%",
        "train_benign_pct": f"{train_pct[BENIGN]:.2f}%",
        "train_ssh_pct": f"{train_pct[SSH]:.2f}%",
        "imbalance_ratio": f"{train[BENIGN] / train[FTP]:,.0f}",
        "numeric_features": f"{len(stats)}",
        "skewed_features": f"{int((stats['skewness'] > 1).sum())}",
        "corr_pairs": f"{len(pairs):,}",
        "corr_pearson_raw_07": f"{c70['pearson_raw']}",
        "corr_pearson_symlog_07": f"{c70['pearson_symlog']}",
        "corr_spearman_07": f"{c70['spearman']}",
        "corr_curved_pairs": f"{int((gap_raw > 0.3).sum()):,}",
        "corr_gap_raw": f"{gap_raw.median():.3f}",
        "corr_gap_symlog": f"{gap_symlog.median():.3f}",
        "redundant_pairs_095": f"{len(redundant)}",
        "heatmap_pairs": f"{heatmap_n * (heatmap_n - 1) // 2}",
        "mi_entropy": f"{entropy:.3f}",
        "mi_high_features": f"{(mi >= 90).sum()}",
        "mi_top_feature": mi.index[0],
        "mi_top_share": f"{mi.iloc[0]:.1f}%",
        "ftp_no_payload": f"{traits[('FTP flows with no payload', FTP)]:.0f}%",
        "ssh_modal_fwd_len": f"{traits[(SSH_MODAL_TRAIT, SSH)]:.1f}%",
        "window_ftp": f"{traits[(WINDOW_TRAIT, FTP)]:.0f}%",
        "window_ssh": f"{traits[(WINDOW_TRAIT, SSH)]:.2f}%",
        "window_benign": f"{traits[(WINDOW_TRAIT, BENIGN)]:.3f}%",
        "port_ftp_21": f"{port_share(FTP):.0f}%",
        "port_ssh_22": f"{port_share(SSH):.0f}%",
        "benign_port_21": f"{benign_ports[21]:.3f}%",
        "benign_port_22": f"{benign_ports[22]:.3f}%",
        "protocol_non_tcp": f"{int(protocol.drop(index=6).sum().sum()):,}",
        "protocol_tcp_benign_share": (
            f"{protocol.loc[6, BENIGN] / protocol.loc[6].sum():.0%}"
        ),
        "outlier_benign_max": f"{outliers[BENIGN].max():.1f}%",
        "ftp_shape_groups": f"{shapes.loc[FTP, 'shapes']}",
        "ssh_shape_groups": f"{shapes.loc[SSH, 'shapes']}",
        "benign_shape_groups": f"{shapes.loc[BENIGN, 'shapes']:,}",
        "ssh_largest_shape": f"{shapes.loc[SSH, 'largest shape share']:.0%}",
        "ftp_duration_range": (
            f"{ftp_pattern.loc['Flow Duration', 'min']:.0f}–"
            f"{ftp_pattern.loc['Flow Duration', 'max']:.0f}"
        ),
        "ftp_bwd_header": f"{ftp_pattern.loc['Bwd Header Len', 'max']:.0f}",
        "ftp_bwd_window": f"{ftp_pattern.loc['Init Bwd Win Byts', 'max']:.0f}",
    }


def _modelling(read: Reader) -> dict[str, str]:
    """Evaluation design, tuning and cross-validated results (notebook 03)."""
    composition = read("3_2_fold_composition", index_col=0)
    splitters = read("3_2_kfold_vs_stratified")
    dummy = read("3_2_dummy_baselines", index_col=0)
    scaling = read("4_1_tree_scaling_check").iloc[0]
    searches = read("4_1_grid_vs_random", index_col=0)
    timing = read("4_1_timing", index_col=0)
    ties = read("4_1_selection_ties", index_col=0)
    stages = read("4_2_baseline_vs_tuned").set_index(["model", "stage", "metric"])
    overfit = read("4_2_train_validation_gap", index_col=0)
    errors = read("4_2_out_of_fold_errors")
    hard_ssh = read("4_2_hard_ssh_flows", index_col=0)

    def fold_range(splitter: str) -> str:
        low, high = composition.loc[splitter, ["min", "max"]].astype(int)
        return f"{low}–{high}"

    macro_sd = splitters[splitters["metric"] == "f1_macro"].set_index("splitter")["std"]
    fit_seconds, predict_ms = timing["fit_seconds"], timing["predict_ms_per_1000"]
    grid, random = searches.loc["GridSearchCV"], searches.loc["RandomizedSearchCV"]
    names = models.MODEL_NAMES
    macro_base = {m: stages.loc[(m, "Baseline", "f1_macro"), "mean"] for m in names}
    macro_tuned = {m: stages.loc[(m, "Tuned", "f1_macro"), "mean"] for m in names}
    weighted = {m: stages.loc[(m, "Tuned", "f1_weighted"), "mean"] for m in names}
    total_errors = (
        errors.groupby("model")["flows"].sum().reindex(names).fillna(0).astype(int)
    )
    best = max(macro_tuned, key=macro_tuned.get)
    worst = min(macro_tuned, key=macro_tuned.get)
    # Changes under 0.001 macro F1 are reported as no change
    improved = [m for m in names if macro_tuned[m] > macro_base[m] + 0.001]
    worse = [m for m in names if macro_tuned[m] < macro_base[m] - 0.001]
    largest_gap = overfit["gap"].idxmax()
    majority = dummy.loc["most_frequent"]
    return {
        "kfold_ftp_range": fold_range("KFold (shuffled)"),
        "strat_ftp_range": fold_range("StratifiedKFold (shuffled)"),
        "kfold_sd": f"{macro_sd['KFold (shuffled)']:.4f}",
        "strat_sd": f"{macro_sd['StratifiedKFold (shuffled)']:.4f}",
        "tree_scaling_agreement": f"{scaling['same prediction share']:.2%}",
        "tree_scaling_valid_rows": f"{int(scaling['validation flows']):,}",
        "grid_fits": f"{int(grid['fits']):,}",
        "grid_seconds": f"{grid['seconds']:.0f}",
        "random_fits": f"{int(random['fits']):,}",
        "random_seconds": f"{random['seconds']:.0f}",
        "grid_best_weighted": f"{grid['best weighted F1']:.5f}",
        "random_best_weighted": f"{random['best weighted F1']:.5f}",
        "fit_fastest": f"{fit_seconds.idxmin()} ({fit_seconds.min():.2f} s)",
        "fit_slowest": f"{fit_seconds.idxmax()} ({fit_seconds.max():.2f} s)",
        "predict_fastest": f"{predict_ms.idxmin()} ({predict_ms.min():.2f} ms)",
        "predict_slowest": f"{predict_ms.idxmax()} ({predict_ms.max():.2f} ms)",
        "ties_models": f"{int((ties['settings within 1 SD'] >= 5).sum())}",
        "cv_weighted_min": f"{min(weighted.values()):.4f}",
        "cv_weighted_max": f"{max(weighted.values()):.4f}",
        "cv_macro_worst": f"{worst} ({macro_tuned[worst]:.4f})",
        "cv_macro_best": f"{best} ({macro_tuned[best]:.5f})",
        "oof_errors_min": f"{total_errors.idxmin()} ({total_errors.min()})",
        "oof_errors_max": f"{total_errors.idxmax()} ({total_errors.max()})",
        "hard_ssh": f"{len(hard_ssh)}",
        "overfit_largest": f"{largest_gap} ({overfit.loc[largest_gap, 'gap']:.4f})",
        "tuning_improved": english_list(improved) or "no model",
        "tuning_worse": english_list(worse) or "no model",
        "dummy_majority_accuracy": f"{majority['test_accuracy_mean']:.2%}",
        "dummy_majority_macro_f1": f"{majority['test_f1_macro_mean']:.4f}",
        "dummy_majority_ftp_recall": f"{majority['test_recall_ftp_mean']:.4f}",
        "dummy_stratified_macro_f1": (
            f"{dummy.loc['stratified', 'test_f1_macro_mean']:.4f}"
        ),
    }


def _evaluation(read: Reader) -> dict[str, str]:
    """Test results, improvements, validation and comparison (notebook 04)."""
    names = models.MODEL_NAMES
    results = read("5_1_test_results", index_col=0)
    importance = read("5_4_importance_dt_rf", index_col=0)
    ablation = read("5_5_ablation_cv").set_index(["model", "variant"])
    ms = read("5_5_macro_selection", index_col=0)
    settings = read("5_5_macro_selected_params", index_col=0)
    regularisation = read("5_5_l1_vs_l2")
    selection = read("5_5_feature_selection")
    tomek_removed = read("5_5_tomek_links").iloc[0]["removed by Tomek links"]
    n_numeric = len(read("2_3_2_descriptive_statistics"))
    n_test_ftp = read("2_2_split_counts", index_col=0).loc[FTP, "test"]

    ab, ab_sd = ablation["f1_macro_mean"], ablation["f1_macro_std"]

    def delta(model: str, variant: str) -> float:
        return ab[(model, variant)] - ab[(model, "main")]

    # A drop of 0.01 macro F1 or more without the TCP settings counts as reliance
    fingerprint_drop = {m: -delta(m, "no_host_fingerprint") for m in names}
    cv_best, cv_sd = ms["cv_f1_macro (macro-selected)"], ms["cv_f1_macro_std"]
    leader = cv_best.idxmax()
    final_name, tied = evaluation.apply_selection_rule(
        cv_best, cv_sd, ms["inference_ms_per_1000"]
    )
    # Recommendation: within 0.01 of the leader and not reliant, then the fastest
    robust = [
        m
        for m in names
        if cv_best[m] >= cv_best[leader] - 0.01 and fingerprint_drop[m] < 0.01
    ]
    recommended = (
        ms.loc[robust, "inference_ms_per_1000"].idxmin() if robust else final_name
    )
    # The rules are re-applied to rounded scores; they must agree with the notebook
    choice = read("5_7_model_choice", index_col=0)["model"]
    if (final_name, recommended) != (choice["selection rule"], choice["recommended"]):
        raise ValueError("The selection rules disagree with the notebook's choice")
    ftp_found = {
        m: int(round(results.loc[m, "recall_ftp"] * n_test_ftp)) for m in names
    }
    reliant = sorted(
        (m for m in names if fingerprint_drop[m] >= 0.01),
        key=fingerprint_drop.get,
        reverse=True,
    )
    class_weight_models = [m for m in names if models.supports_class_weight(m)]
    class_weight = {m: delta(m, "class_weight") for m in class_weight_models}
    no_res = {m: delta(m, "no_resampling") for m in names}
    tomek = {m: delta(m, "tomek_links") for m in names}
    knn_settings = settings.loc[models.KNN, "model settings"]
    k_match = re.search(r"n_neighbors=(\d+)", knn_settings)

    # The sparsest L1 model within one SD of the selected Logistic Regression
    lr_cv = cv_best[models.LOGREG] - cv_sd[models.LOGREG]
    l1 = regularisation[regularisation["penalty"] == "L1 (lasso)"]
    sparse = l1[l1["cv_f1_macro_mean"] >= lr_cv].sort_values("features_used").iloc[0]
    l2_same_c = regularisation[
        (regularisation["penalty"] == "L2 (ridge)")
        & (regularisation["C"] == sparse["C"])
    ].iloc[0]

    by_threshold = selection.set_index(["threshold", "model"])
    kept, held, worst_drop, worst_model = {}, {}, {}, {}
    for t in config.CORRELATION_THRESHOLDS:
        rows = by_threshold.loc[t]
        kept[t] = rows["numeric features kept"].iloc[0]
        held[t] = int(rows["within 1 SD of main"].sum())
        worst_drop[t] = rows["change in macro F1"].min()
        worst_model[t] = rows["change in macro F1"].idxmin()

    def ranges(values: dict[str, float]) -> str:
        return f"{min(values.values()):+.4f} to {max(values.values()):+.4f}"

    numbers = {
        "test_errors_min": f"{int(results['test_errors'].min())}",
        "test_errors_max": f"{int(results['test_errors'].max())}",
        "test_macro_min": f"{results['f1_macro'].min():.4f}",
        "test_macro_max": f"{results['f1_macro'].max():.4f}",
        "ftp_found_min": f"{min(ftp_found.values())}",
        "dt_features_used": f"{int((importance[models.TREE] > 0).sum())}",
        "dt_top3_share": _pct(importance[models.TREE].nlargest(3).sum(), 1),
        "rf_top3_share": _pct(importance[models.FOREST].nlargest(3).sum(), 1),
        "port_gain_models": (
            f"{sum(delta(m, 'with_dst_port') > ab_sd[(m, 'main')] for m in names)}"
        ),
        "fingerprint_reliant": english_list(reliant) or "no model",
        "fingerprint_not_reliant": english_list(m for m in names if m not in reliant),
        "fingerprint_reliant_n": f"{len(reliant)}",
        "fingerprint_max_drop": (
            f"{fingerprint_drop[reliant[0]]:.4f} ({reliant[0]})" if reliant else "none"
        ),
        # Adding 0.0 turns a rounded -0.0 into 0.0, so it never prints "-0.0000"
        "tree_fingerprint_drop": (
            f"{round(fingerprint_drop[models.TREE], 4) + 0.0:.4f}"
        ),
        "tomek_removed": f"{tomek_removed}",
        "tomek_range": ranges(tomek),
        "class_weight_range": ranges(class_weight),
        "class_weight_models": english_list(class_weight_models),
        "smote_helped": english_list(m for m in names if no_res[m] < -cv_sd[m])
        or "no model",
        "no_resampling_range": ranges(no_res),
        # A setting left out of the table is the project's default
        "knn_k": k_match.group(1) if k_match else str(KNN_DEFAULT_K),
        "ms_macro_worst": f"{cv_best.idxmin()} ({cv_best.min():.4f})",
        "ms_macro_worst_name": cv_best.idxmin(),
        "l1_c": f"{sparse['C']:g}",
        "l1_kept": f"{int(sparse['features_used'])}",
        "l1_total": f"{int(sparse['features_used'] + sparse['features_removed'])}",
        "l1_macro": f"{sparse['cv_f1_macro_mean']:.4f}",
        "l2_macro": f"{l2_same_c['cv_f1_macro_mean']:.4f}",
        "fs_kept_070": f"{kept[0.70]}",
        "fs_kept_095": f"{kept[0.95]}",
        "fs_numeric": f"{n_numeric}",
        "fs_held_070": f"{held[0.70]}",
        "fs_held_095": f"{held[0.95]}",
        "fs_drop_models_070": f"{len(names) - held[0.70]}",
        "fs_worst_070": f"{worst_drop[0.70]:+.4f} ({worst_model[0.70]})",
        "final_model": final_name,
        "final_cv_macro": f"{cv_best[final_name]:.5f}",
        "tied_models": english_list(tied),
        "final_test_macro": f"{ms.loc[final_name, 'test_f1_macro']:.4f}",
        "final_test_errors": f"{ms.loc[final_name, 'test_errors']}",
        "final_ms": f"{ms.loc[final_name, 'inference_ms_per_1000']:.2f}",
        "recommended_model": recommended,
        "recommended_ms": f"{ms.loc[recommended, 'inference_ms_per_1000']:.2f}",
        "recommended_test_errors": f"{ms.loc[recommended, 'test_errors']}",
        "recommended_cv_macro": (
            f"{cv_best[recommended]:.5f} ± {cv_sd[recommended]:.5f}"
        ),
    }
    numbers.update(_validation(read, final_name, recommended))
    return numbers


def _validation(read: Reader, final_name: str, recommended: str) -> dict[str, str]:
    """Step 5 (v) and Step 6 checks of notebook 04."""
    names = models.MODEL_NAMES
    overlap = read("5_6_naive_overlap", index_col=0)["share already in training set"]
    naive = read("5_6_naive_split_scores", index_col=0).iloc[:, 0]
    curves = read("5_6_learning_curves").groupby("model", sort=False).last()
    final_gap = (curves["train_mean"] - curves["valid_mean"]).reindex(names)
    largest_gap = final_gap.idxmax()

    unseen = read("5_6_unseen_day", index_col=0)
    stages = read("5_6_unseen_day_stages", index_col=0)
    dos_flags = read("5_6_unseen_dos_fingerprint", index_col=0)
    dos_window = read("5_6_unseen_dos_window", index_col=0).iloc[:, 0]
    tree_report = read("5_6_unseen_day_tree_without_fingerprint", index_col=0)
    tree_errors = read("5_6_tree_without_fingerprint_test", index_col=0).iloc[0, 0]
    alarms = unseen["benign false alarms"]
    fa_count = (alarms * int(stages.loc["sampled", BENIGN])).round().astype(int)
    rec = unseen.loc[recommended]

    def flagged(report: pd.DataFrame, attack: str) -> float:
        return 1 - report.loc[attack, "predicted Benign"]

    numbers = {
        "naive_ftp_overlap": f"{overlap.get(FTP, float('nan')):.2%}",
        "naive_ssh_overlap": f"{overlap.get(SSH, float('nan')):.1%}",
        "naive_rf_macro": f"{naive['f1_macro']:.4f}",
        "lc_largest_gap": f"{final_gap[largest_gap]:.4f} ({largest_gap})",
        "unseen_benign_n": f"{int(stages.loc['sampled', BENIGN]):,}",
        "unseen_removed_known": f"{int(stages.loc['removed_as_known', BENIGN]):,}",
        "unseen_fa_rec": _pct(rec["benign false alarms"], 2),
        "unseen_fa_rec_pct": _pct(rec["benign false alarms"], 3),
        "unseen_fa_final": _pct(unseen.loc[final_name, "benign false alarms"], 2),
        "unseen_fa_min": f"{_pct(alarms.min(), 2)} ({alarms.idxmin()})",
        "unseen_fa_max": f"{_pct(alarms.max(), 2)} ({alarms.idxmax()})",
        "unseen_fa_count_rec": f"{int(fa_count[recommended])}",
        "unseen_fa_count_min": f"{fa_count.min()}",
        "unseen_fa_count_max": f"{fa_count.max()}",
        "unseen_fewest_fa": english_list(
            m for m in names if fa_count[m] == fa_count.min()
        ),
        "unseen_most_fa": english_list(
            m for m in names if fa_count[m] == fa_count.max()
        ),
        "unseen_ge_flagged_rec": _pct(rec[f"{GOLDENEYE} flagged"], 0),
        "unseen_sl_flagged_rec": _pct(rec[f"{SLOWLORIS} flagged"], 0),
        "unseen_ge_flagged_knn": _pct(
            unseen.loc[models.KNN, f"{GOLDENEYE} flagged"], 0
        ),
        "unseen_missed_rec": _pct(
            1 - min(rec[f"{GOLDENEYE} flagged"], rec[f"{SLOWLORIS} flagged"]), 0
        ),
        "unseen_ge_fingerprint": _pct(dos_window.get(GOLDENEYE, 0), 0),
        "unseen_sl_fingerprint": _pct(dos_window.get(SLOWLORIS, 0), 0),
        "unseen_flagged_fingerprint_rec": _pct(
            dos_flags.loc[recommended, "share of flagged with fingerprint"], 0
        ),
        "unseen_dos_fingerprint_all": _pct(dos_window["All DoS flows"], 0),
        "no_fp_test_errors": f"{tree_errors}",
        "no_fp_ge_flagged": _pct(flagged(tree_report, GOLDENEYE), 0),
        "no_fp_sl_flagged": _pct(flagged(tree_report, SLOWLORIS), 0),
    }
    numbers.update(_neighbours(read))
    nofp_numbers, nofp_choice = _without_fingerprint(read)
    numbers.update(nofp_numbers)
    numbers.update(_time_split(read, nofp_choice))
    numbers.update(_seeds(read, final_name, nofp_choice))
    return numbers


def _neighbours(read: Reader) -> dict[str, str]:
    """Step 6 (e): near-copies between training and test flows."""
    table = read("5_6_nearest_neighbour", index_col=[0, 1])
    space = read("5_6_neighbour_space", index_col=0)["value"]
    distance = read("5_6_knn_errors_by_distance", index_col=0)["k-NN errors"]
    test_s, train_s = table.loc["test → train"], table.loc["train ↔ train"]
    unseen_s = table.loc["15 Feb → train"]
    dos_median = space["median distance, 15 Feb DoS flows"]
    test_median = space["median distance, test flows"]
    return {
        "nn_dims": f"{int(space['k-NN feature dimensions'])}",
        "nn_ssh_test_within": f"{test_s.loc[SSH, 'share < 0.001']:.1%}",
        "nn_test_within": f"{test_s.loc['All', 'share < 0.001']:.1%}",
        "nn_test_median": f"{test_s.loc['All', 'median']:.6f}",
        "nn_train_median": f"{train_s.loc['All', 'median']:.6f}",
        "nn_ftp_test_median": f"{test_s.loc[FTP, 'median']:.4f}",
        "nn_unseen_benign_median": f"{unseen_s.loc[BENIGN, 'median']:.6f}",
        "nn_unseen_dos_median": f"{dos_median:.2f}",
        "nn_ratio_unseen_test": f"{dos_median / test_median:,.0f}",
        "nn_knn_errors_far": f"{int(distance.iloc[1:].sum())}",
        "nn_knn_errors": f"{int(distance.sum())}",
    }


def _without_fingerprint(read: Reader) -> tuple[dict[str, str], str]:
    """Step 5 (v) and Step 6 (d): models re-tuned without the TCP settings."""
    names = models.MODEL_NAMES
    selection = read("5_5_nofp_selection", index_col=0)
    test = read("5_5_nofp_selected_test").iloc[0]
    unseen = read("5_6_unseen_day_nofp_selected", index_col=0)
    cv, sd = selection["cv_f1_macro"], selection["cv_f1_macro_std"]
    choice, tied = evaluation.apply_selection_rule(
        cv, sd, selection["inference_ms_per_1000"]
    )
    # The rule is re-applied to the saved scores; it must agree with the notebook
    if choice != selection.index[selection["selected"]][0]:
        raise ValueError("The selection rule disagrees with the notebook's choice")
    change = selection["change vs main"]
    reliant = [m for m in names if change[m] <= -0.01]
    benign = unseen.loc[BENIGN]
    false_alarms = int(round((1 - benign["predicted Benign"]) * benign["flows"]))
    numbers = {
        "nofp_reliant": english_list(reliant) or "no model",
        "nofp_reliant_n": f"{len(reliant)}",
        "nofp_recommended": choice,
        "nofp_tied": english_list(tied),
        "nofp_cv_macro": f"{cv[choice]:.5f} ± {sd[choice]:.5f}",
        "nofp_best_model": cv.idxmax(),
        "nofp_cv_best": f"{cv.max():.5f}",
        "nofp_cv_worst": f"{cv.min():.4f} ({cv.idxmin()})",
        "nofp_largest_loss": f"{-change.min():.4f} ({change.idxmin()})",
        "nofp_ms": f"{selection.loc[choice, 'inference_ms_per_1000']:.2f}",
        "nofp_test_macro": f"{test['f1_macro']:.4f}",
        "nofp_test_errors": f"{test['test_errors']}",
        "nofp_test_ftp_recall": f"{test['recall_ftp']:.2f}",
        "nofp_unseen_fa": f"{false_alarms}",
        "nofp_unseen_ge_flagged": _pct(
            1 - unseen.loc[GOLDENEYE, "predicted Benign"], 0
        ),
        "nofp_unseen_sl_flagged": _pct(
            1 - unseen.loc[SLOWLORIS, "predicted Benign"], 0
        ),
    }
    return numbers, choice


def _time_split(read: Reader, nofp_choice: str) -> dict[str, str]:
    """Step 6 (f): time-ordered split."""
    table = read("5_6_time_ordered_split", index_col=0)
    test_counts = read("5_6_time_ordered_test_counts", index_col=0).iloc[:, 0]
    per_model = table.loc[list(models.MODEL_NAMES)]
    nofp = table.loc[f"{nofp_choice} without TCP settings"]
    in_window = per_model["false alarms in SSH window"].sum()
    return {
        "ts_benign_n": f"{int(test_counts[BENIGN]):,}",
        "ts_fa_min": f"{int(per_model['false alarms'].min())}",
        "ts_fa_max": f"{int(per_model['false alarms'].max())}",
        "ts_missed_max": f"{int(per_model['missed attacks'].max())}",
        "ts_fa_in_window": _pct(in_window / per_model["false alarms"].sum(), 1),
        "ts_recall_min": f"{per_model['attack recall min'].min():.4f}",
        "ts_nofp_errors": f"{int(nofp['errors'])}",
        "ts_nofp_fa": f"{int(nofp['false alarms'])}",
    }


def _seeds(read: Reader, final_name: str, nofp_choice: str) -> dict[str, str]:
    """Step 6 (g): the selection rules under other fold seeds."""
    table = read("5_6_cv_seed_stability")
    scores = read("5_6_cv_seed_scores")
    main = table[table["rule"] == "main"]
    nofp = table[table["rule"] == "without TCP settings"]
    # Section 5 Step 6 states that the tree "always stays within 0.01".
    if not (main["tree gap to leader"] < 0.01).all():
        raise ValueError(
            "Section 5 Step 6 of the report states the tree is always within 0.01"
        )
    tree = scores[(scores["rule"] == "main") & (scores["model"] == models.TREE)]
    tree_scores = tree["cv_f1_macro"]
    main_wins = int((main["selected"] == final_name).sum())
    others = english_list(sorted(set(main["selected"]) - {final_name}))
    if main_wins == len(main):
        clause = f"in all {len(main)} cases"
    else:
        clause = f"{main_wins} of {len(main)} times, otherwise the {others}"
    return {
        "seed_n": f"{main['seed'].nunique()}",
        "seed_final_wins": f"{main_wins}",
        "seed_choice_clause": clause,
        "seed_other_choice": others or "no other model",
        "seed_tree_within": f"{int((main['tree gap to leader'] < 0.01).sum())}",
        "seed_tree_range": f"{tree_scores.min():.4f}–{tree_scores.max():.4f}",
        "seed_nofp_wins": f"{int((nofp['selected'] == nofp_choice).sum())}",
        "seed_nofp_other": english_list(sorted(set(nofp["selected"]) - {nofp_choice}))
        or "no other model",
    }


def build(tables_dir: Path = config.TABLES_DIR) -> dict[str, str]:
    """Compute every number the report quotes from the saved result tables.

    Parameters
    ----------
    tables_dir : Path
        Folder holding the CSV tables the four notebooks save.

    Returns
    -------
    dict[str, str]
        Formatted values keyed by the names the report uses, sorted by key.

    Raises
    ------
    ValueError
        If a table no longer supports a statement the report makes.
    """
    read = _reader(Path(tables_dir))
    numbers = {}
    for part in (_data_preparation, _exploration, _modelling, _evaluation):
        numbers.update(part(read))
    return dict(sorted(numbers.items()))


def write(numbers: dict[str, str], path: Path | None = None) -> Path:
    """Write the numbers as sorted JSON, one key per line, and return the path.

    The default path is `NUMBERS_JSON`, read at call time.
    """
    path = path or NUMBERS_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = dict(sorted(numbers.items()))
    path.write_text(json.dumps(ordered, indent=1, ensure_ascii=False) + "\n")
    return path


def main() -> None:
    """Build reports/numbers.json from reports/tables/."""
    numbers = build()
    path = write(numbers)
    print(f"Wrote {len(numbers)} values to {path.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
