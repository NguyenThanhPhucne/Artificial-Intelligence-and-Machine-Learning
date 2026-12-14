"""Shared figure style, class colours and PNG export for the report figures.

One colour per class is reused in every figure. The three hues (blue, orange, aqua)
come from a categorical palette that stays distinguishable under common forms of
colour-vision deficiency; aqua has low contrast on white, so value labels are drawn
directly instead of relying on colour alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from . import config
from .models import MODEL_NAMES

CLASS_ORDER = ["Benign", "FTP-BruteForce", "SSH-Bruteforce"]
MODEL_ORDER = list(MODEL_NAMES)
# Models are a second categorical dimension: neutral inks never borrow a class colour.
BASELINE_INK = "#898781"
TUNED_INK = "#0b0b0b"
CLASS_COLORS = {
    "Benign": "#2a78d6",
    "FTP-BruteForce": "#eb6834",
    "SSH-Bruteforce": "#1baf7a",
}

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"

# Diverging map for correlations: blue (negative), grey (zero), red (positive).
# A grey midpoint makes "no correlation" read as absence, not as a third colour.
CORRELATION_CMAP = LinearSegmentedColormap.from_list(
    "corr", ["#104281", "#2a78d6", "#f0efec", "#e34948", "#8f1d1d"]
)


def apply_style() -> None:
    """Set a quiet, print-friendly matplotlib style (light grid, muted axes)."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "text.color": INK,
            "legend.frameon": False,
            "figure.dpi": 110,
        }
    )


def save_figure(fig: Figure, name: str, folder: Path = config.FIGURES_DIR) -> Path:
    """Save a figure as a PNG at ``config.FIGURE_DPI`` and return its path.

    Parameters
    ----------
    fig : Figure
        Figure to save.
    name : str
        File name without extension.
    folder : Path
        Output directory, created if missing.

    Returns
    -------
    Path
        Path of the written PNG.

    """
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return path


def plot_class_distribution(raw_counts: pd.Series, train_counts: pd.Series) -> Figure:
    """Plot class sizes in the raw file and in the training set as horizontal bars.

    The x-axis is logarithmic because FTP-BruteForce has 37 training flows next to
    about 51,000 benign ones. Every bar carries its count and share as a direct label.

    Parameters
    ----------
    raw_counts : pd.Series
        Flow count per class in the raw file.
    train_counts : pd.Series
        Flow count per class in the training set.

    Returns
    -------
    Figure
        Two-panel figure.

    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.8), sharey=True)
    panels = [
        (axes[0], raw_counts, f"Raw file ({raw_counts.sum():,} flows)"),
        (
            axes[1],
            train_counts,
            f"Training set after de-duplication ({train_counts.sum():,} flows)",
        ),
    ]
    for ax, counts, title in panels:
        counts = counts.reindex(CLASS_ORDER)
        positions = np.arange(len(CLASS_ORDER))
        ax.barh(
            positions, counts, height=0.6, color=[CLASS_COLORS[c] for c in CLASS_ORDER]
        )
        for pos, value in zip(positions, counts, strict=True):
            ax.text(
                value * 1.25,
                pos,
                f"{value:,} ({value / counts.sum():.2%})",
                va="center",
                fontsize=9,
                color=INK,
            )
        ax.set_xscale("log")
        ax.set_xlim(10, counts.max() * 40)
        ax.set_yticks(positions, CLASS_ORDER)
        ax.set_xlabel("Flows (log scale)")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    # The panels share the y-axis, so one inversion puts Benign on top in both.
    axes[0].invert_yaxis()
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(corr: pd.DataFrame, annotate_above: float = 0.9) -> Figure:
    """Plot a lower-triangle heatmap of Pearson correlations on a fixed -1..1 scale.

    Values are printed only in cells with |r| >= `annotate_above`, the redundant
    pairs; labelling all 190 cells would bury them.

    Parameters
    ----------
    corr : pd.DataFrame
        Square correlation matrix.
    annotate_above : float
        Absolute correlation from which a cell is labelled.

    Returns
    -------
    Figure
        Heatmap figure.

    """
    # Dropping the first row and last column removes the empty diagonal edge.
    values = corr.to_numpy()[1:, :-1]
    rows, cols = corr.index[1:], corr.columns[:-1]
    masked = np.ma.masked_where(np.triu(np.ones_like(values, dtype=bool), k=1), values)

    fig, ax = plt.subplots(figsize=(9.5, 8))
    image = ax.imshow(masked, cmap=CORRELATION_CMAP, vmin=-1, vmax=1)
    for i in range(len(rows)):
        for j in range(i + 1):
            r = values[i, j]
            if abs(r) >= annotate_above:
                ax.text(
                    j,
                    i,
                    f"{r:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="#ffffff" if abs(r) > 0.75 else INK,
                )
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.7, pad=0.02)
    bar.set_label("Pearson r on symlog-transformed values")
    bar.outline.set_visible(False)
    ax.set_title("Correlation of the 20 highest-variance features (training set)")
    fig.tight_layout()
    return fig


def plot_class_boxplots(
    X: pd.DataFrame, y: pd.Series, columns: list[str], ncols: int = 3
) -> Figure:
    """Plot one box plot per feature and class on a symlog y-axis.

    A symlog axis is linear near zero and logarithmic beyond, so zeros, the -1 window
    marker and multi-kilobyte values share one scale. Whiskers follow Tukey's
    1.5 x IQR rule.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Class labels aligned with `X`.
    columns : list[str]
        Features to draw, one panel each.
    ncols : int
        Panels per row.

    Returns
    -------
    Figure
        Grid of box plots.

    """
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4 * ncols, 3.3 * nrows), squeeze=False
    )
    sizes = y.value_counts()
    tick_labels = [f"{c.split('-')[0]}\n(n={sizes.get(c, 0):,})" for c in CLASS_ORDER]
    # The grid may have spare axes (hidden later), so zip stops early on purpose.
    for ax, column in zip(axes.flat, columns, strict=False):
        groups = [X.loc[y == c, column].to_numpy() for c in CLASS_ORDER]
        boxes = ax.boxplot(
            groups,
            widths=0.5,
            patch_artist=True,
            showfliers=True,
            medianprops={"linewidth": 2.2},
            flierprops={
                "marker": "o",
                "markersize": 2,
                "markeredgewidth": 0,
                "alpha": 0.35,
            },
        )
        # Attack boxes often collapse to a single line, so the median takes the class
        # colour to keep the class identifiable even with zero IQR.
        for patch, median, flier, cls in zip(
            boxes["boxes"], boxes["medians"], boxes["fliers"], CLASS_ORDER, strict=True
        ):
            patch.set_facecolor(CLASS_COLORS[cls] + "59")  # ~35% opacity fill
            patch.set_edgecolor(CLASS_COLORS[cls])
            median.set_color(CLASS_COLORS[cls])
            flier.set_markerfacecolor(CLASS_COLORS[cls])
        for whisker in boxes["whiskers"] + boxes["caps"]:
            whisker.set_color(INK_MUTED)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_xticks(range(1, len(CLASS_ORDER) + 1), tick_labels, fontsize=8)
        ax.set_title(column)
        ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Value (symlog scale)")
    for ax in list(axes.flat)[len(columns) :]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def plot_cv_comparison(scores: pd.DataFrame, metrics: dict[str, str]) -> Figure:
    """Plot baseline versus tuned cross-validation scores, one panel per metric.

    Every score is close to 1, so dots with +/- 1 SD bars on a zoomed axis show
    differences that bars from zero would hide. Exact values belong in a table.

    Parameters
    ----------
    scores : pd.DataFrame
        Columns model, stage ("Baseline" or "Tuned"), metric, mean and std.
    metrics : dict[str, str]
        Metric name mapped to the panel title.

    Returns
    -------
    Figure
        Dot plot with one panel per metric.

    """
    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(4.2 * len(metrics), 0.42 * len(MODEL_ORDER) + 1.3),
        sharey=True,
    )
    axes = np.atleast_1d(axes)
    positions = {model: i for i, model in enumerate(MODEL_ORDER)}
    for ax, (metric, label) in zip(axes, metrics.items(), strict=True):
        subset = scores[scores["metric"] == metric]
        lows = (subset["mean"] - subset["std"]).min()
        # A score cannot exceed 1, so the upper error bar is clipped there.
        highs = np.minimum(subset["mean"] + subset["std"], 1.0).max()
        for stage, ink, marker, offset in (
            ("Baseline", BASELINE_INK, "o", -0.15),
            ("Tuned", TUNED_INK, "D", 0.15),
        ):
            rows = subset[subset["stage"] == stage]
            ys = rows["model"].map(positions) + offset
            upper = np.minimum(rows["std"], 1.0 - rows["mean"])
            ax.errorbar(
                rows["mean"],
                ys,
                xerr=[rows["std"], upper],
                fmt=marker,
                color=ink,
                markersize=6,
                capsize=3,
                linewidth=1.2,
                label=stage,
            )
        span = max(highs - lows, 1e-4)
        ax.set_xlim(lows - span * 0.1, highs + span * 0.1)
        # Avoids matplotlib's offset notation for ticks ("-0.0002 +1").
        ax.ticklabel_format(axis="x", useOffset=False)
        # Scores differ in the fourth decimal; four ticks avoid overlapping labels.
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(label)
        ax.set_xlabel("Cross-validation score (mean ± 1 SD)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(MODEL_ORDER)), MODEL_ORDER)
    axes[0].set_ylim(len(MODEL_ORDER) - 0.5, -0.6)
    axes[-1].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    return fig


def plot_timing(timing: pd.DataFrame) -> Figure:
    """Plot training time and inference time per 1,000 flows as two bar panels.

    The quantities have different units, so each gets its own axis instead of a
    dual-axis chart.

    Parameters
    ----------
    timing : pd.DataFrame
        Columns model, fit_seconds and predict_ms_per_1000.

    Returns
    -------
    Figure
        Two-panel bar chart.

    """
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 0.36 * len(MODEL_ORDER) + 1.2), sharey=True
    )
    panels = [
        ("fit_seconds", "Training time on 60,000 flows (s)", "{:.2f} s"),
        ("predict_ms_per_1000", "Inference time per 1,000 flows (ms)", "{:.2f} ms"),
    ]
    timing = timing.set_index("model").reindex(MODEL_ORDER)
    positions = np.arange(len(MODEL_ORDER))
    for ax, (column, title, fmt) in zip(axes, panels, strict=True):
        values = timing[column]
        ax.barh(positions, values, height=0.55, color=INK_SECONDARY)
        for pos, value in zip(positions, values, strict=True):
            ax.text(
                value + values.max() * 0.02,
                pos,
                fmt.format(value),
                va="center",
                fontsize=9,
            )
        ax.set_xlim(0, values.max() * 1.25)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(positions, MODEL_ORDER)
    axes[0].invert_yaxis()
    fig.tight_layout()
    return fig


def _share_label(share: float) -> str:
    """Format a share with two decimals without rounding extremes to 0% or 100%."""
    if 0 < share < 0.0001:
        return "<0.01%"
    if 0.9999 < share < 1:
        return ">99.99%"
    return f"{share:.2%}"


def plot_confusion_matrices(
    results: dict[str, tuple[np.ndarray, np.ndarray]], title_suffix: str
) -> Figure:
    """Plot one confusion matrix per model, coloured by the row-normalised share.

    Colouring by recall makes the 37-flow FTP row as visible as the 50,000-flow Benign
    row; each cell also prints the count.

    Parameters
    ----------
    results : dict[str, tuple[np.ndarray, np.ndarray]]
        Model name mapped to (true labels, predicted labels).
    title_suffix : str
        Figure title.

    Returns
    -------
    Figure
        Grid of confusion matrices.

    """
    from sklearn.metrics import confusion_matrix

    ncols = min(4, len(results))
    nrows = int(np.ceil(len(results) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.3 * ncols, 4.0 * nrows), squeeze=False
    )
    for ax in axes.flat[len(results) :]:
        ax.set_visible(False)
    axes = axes.flat
    short = [c.split("-")[0] for c in CLASS_ORDER]
    cmap = LinearSegmentedColormap.from_list(
        "recall", ["#ffffff", "#cde2fb", "#2a78d6", "#104281"]
    )
    # The grid may have spare axes (hidden later), so zip stops early on purpose.
    for ax, (name, (y_true, y_pred)) in zip(axes, results.items(), strict=False):
        counts = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
        shares = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(shares, cmap=cmap, vmin=0, vmax=1)
        for i in range(len(CLASS_ORDER)):
            for j in range(len(CLASS_ORDER)):
                # Two decimals: 5 of 50,857 flows is 0.01%, which one decimal would
                # print as 0.0%.
                label = (
                    "0"
                    if counts[i, j] == 0
                    else f"{counts[i, j]:,}\n({_share_label(shares[i, j])})"
                )
                ax.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#ffffff" if shares[i, j] > 0.6 else INK,
                )
        ax.set_xticks(range(len(short)), short)
        ax.set_yticks(range(len(short)), short)
        ax.set_xlabel("Predicted class")
        ax.set_title(name, fontsize=10)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    for ax in list(axes)[::ncols]:
        ax.set_ylabel("True class")
    fig.suptitle(title_suffix, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_cv_vs_test(table: pd.DataFrame, metrics: dict[str, str]) -> Figure:
    """Plot cross-validation mean ± SD next to the test score, one panel per metric.

    Both sit on one axis to show whether the test score falls inside the range the
    cross-validation predicted.

    Parameters
    ----------
    table : pd.DataFrame
        Columns model, metric, cv_mean, cv_std and test.
    metrics : dict[str, str]
        Metric name mapped to the panel title.

    Returns
    -------
    Figure
        Dot plot with one panel per metric.

    """
    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(5 * len(metrics), 0.42 * len(MODEL_ORDER) + 1.3),
        sharey=True,
    )
    axes = np.atleast_1d(axes)
    positions = {model: i for i, model in enumerate(MODEL_ORDER)}
    for ax, (metric, label) in zip(axes, metrics.items(), strict=True):
        rows = table[table["metric"] == metric]
        ys = rows["model"].map(positions)
        cv_upper = np.minimum(rows["cv_std"], 1.0 - rows["cv_mean"])
        ax.errorbar(
            rows["cv_mean"],
            ys - 0.15,
            xerr=[rows["cv_std"], cv_upper],
            fmt="o",
            color=BASELINE_INK,
            markersize=6,
            capsize=3,
            linewidth=1.2,
            label="Cross-validation (mean ± 1 SD)",
        )
        ax.plot(
            rows["test"],
            ys + 0.15,
            "D",
            color=TUNED_INK,
            markersize=6,
            label="Test set",
        )
        low = min((rows["cv_mean"] - rows["cv_std"]).min(), rows["test"].min())
        span = max(1.0 - low, 1e-4)
        ax.set_xlim(low - span * 0.1, 1.0 + span * 0.05)
        ax.ticklabel_format(axis="x", useOffset=False)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(label)
        ax.set_xlabel("Score")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(MODEL_ORDER)), MODEL_ORDER)
    axes[0].set_ylim(len(MODEL_ORDER) - 0.5, -0.6)
    # The legend sits below the panels: inside one it would cover an error bar.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=2,
        fontsize=9,
    )
    return fig


def plot_ablation(table: pd.DataFrame, variant_labels: dict[str, str]) -> Figure:
    """Plot CV macro F1 (mean ± 1 SD) per pipeline variant, one panel per model.

    The main pipeline is black and the variants are grey; a vertical line at the main
    score turns each change into a shift left or right of that line.

    Parameters
    ----------
    table : pd.DataFrame
        Columns model, variant, f1_macro_mean and f1_macro_std.
    variant_labels : dict[str, str]
        Variant key mapped to its axis label.

    Returns
    -------
    Figure
        Grid of dot plots.

    """
    ncols = 4
    nrows = int(np.ceil(len(MODEL_ORDER) / ncols))
    variants = list(variant_labels)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.6 * ncols, (0.3 * len(variants) + 1.0) * nrows),
        sharey=True,
        squeeze=False,
    )
    low = (table["f1_macro_mean"] - table["f1_macro_std"]).min()
    # The grid may have spare axes (hidden later), so zip stops early on purpose.
    for ax, model in zip(axes.flat, MODEL_ORDER, strict=False):
        rows = table[table["model"] == model].set_index("variant").reindex(variants)
        main = rows.loc["main", "f1_macro_mean"]
        ax.axvline(main, color=GRID, linewidth=1.5, zorder=0)
        for i, variant in enumerate(variants):
            mean, std = (
                rows.loc[variant, "f1_macro_mean"],
                rows.loc[variant, "f1_macro_std"],
            )
            # Variant not applicable to this model (no class_weight parameter).
            if np.isnan(mean):
                ax.text(low, i, "  n/a", va="center", fontsize=8, color=INK_MUTED)
                continue
            ink = TUNED_INK if variant == "main" else BASELINE_INK
            ax.errorbar(
                mean,
                i,
                xerr=[[std], [min(std, 1.0 - mean)]],
                fmt="D" if variant == "main" else "o",
                color=ink,
                markersize=6,
                capsize=3,
                linewidth=1.2,
            )
        ax.set_xlim(low - (1 - low) * 0.1, 1.0 + (1 - low) * 0.05)
        ax.set_title(model, fontsize=10)
        ax.set_xlabel("CV macro F1 (mean ± 1 SD)", fontsize=8)
        ax.grid(axis="y", visible=False)
    for ax in axes[:, 0]:
        ax.set_yticks(
            range(len(variants)), [variant_labels[v] for v in variants], fontsize=8
        )
        ax.set_ylim(len(variants) - 0.5, -0.5)
    fig.tight_layout()
    return fig


def plot_importance(importance: pd.Series, title: str, xlabel: str) -> Figure:
    """Plot the top features as horizontal bars, largest at the top, with values.

    Parameters
    ----------
    importance : pd.Series
        Importance per feature.
    title : str
        Axes title.
    xlabel : str
        Axis label.

    Returns
    -------
    Figure
        Bar chart.

    """
    importance = importance.sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(importance) + 1))
    positions = np.arange(len(importance))
    ax.barh(positions, importance.to_numpy(), height=0.6, color=INK_SECONDARY)
    for pos, value in zip(positions, importance.to_numpy(), strict=True):
        ax.text(
            value + importance.max() * 0.01,
            pos,
            f"{value:.3f}",
            va="center",
            fontsize=8,
        )
    ax.set_yticks(positions, importance.index, fontsize=8.5)
    ax.set_xlim(0, importance.max() * 1.15)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# --- Figures for EDA, scaling, comparison and learning curves ---


def plot_histograms(
    X: pd.DataFrame, columns: list[str], stats: pd.DataFrame, ncols: int = 3
) -> Figure:
    """Plot a histogram per feature with skewness and kurtosis in the title.

    On a linear axis these heavy-tailed features fall almost entirely in the first
    bin, so the x-axis is symlog with bins spaced on the same scale. Skewness and
    kurtosis are computed on the raw values.

    Parameters
    ----------
    X : pd.DataFrame
        Training features.
    columns : list[str]
        Features to draw, one panel each.
    stats : pd.DataFrame
        Per-feature table with skewness and kurtosis columns.
    ncols : int
        Panels per row.

    Returns
    -------
    Figure
        Grid of histograms.

    """
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4 * ncols, 2.9 * nrows), squeeze=False
    )
    # The grid may have spare axes (hidden later), so zip stops early on purpose.
    for ax, column in zip(axes.flat, columns, strict=False):
        values = X[column].to_numpy(dtype=float)
        transformed = np.sign(values) * np.log1p(np.abs(values))
        edges = np.linspace(transformed.min(), transformed.max(), 41)
        bins = np.sign(edges) * np.expm1(np.abs(edges))
        ax.hist(values, bins=np.unique(bins), color=INK_SECONDARY, alpha=0.85)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_yscale("log")
        ax.set_title(
            f"{column}\nskew {stats.loc[column, 'skewness']:.1f}, "
            f"kurtosis {stats.loc[column, 'kurtosis']:.0f}",
            fontsize=9.5,
        )
        ax.set_xlabel("Value (symlog scale)", fontsize=8)
        ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Flows (log scale)")
    for ax in list(axes.flat)[len(columns) :]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def plot_scatter(
    X: pd.DataFrame,
    y: pd.Series,
    x_col: str,
    y_col: str,
    max_per_class: int = 3_000,
    seed: int = config.SEED,
) -> Figure:
    """Plot two features against each other, coloured by class, on symlog axes.

    Benign has about 51,000 flows, so at most `max_per_class` random flows are drawn
    per class (all 37 FTP flows are kept). Rare classes are drawn last so benign
    points do not hide them.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Class labels aligned with `X`.
    x_col, y_col : str
        Features on the x- and y-axis.
    max_per_class : int
        Maximum number of flows drawn per class.
    seed : int
        Random state for the subsample.

    Returns
    -------
    Figure
        Scatter plot.

    """
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    rng = np.random.default_rng(seed)
    # Attack flows are so uniform that thousands share one (x, y) pair and show as a
    # single dot; the legend gives the number of distinct points per class.
    distinct = (
        X[[x_col, y_col]]
        .groupby(y, observed=True)
        .apply(lambda g: len(g.drop_duplicates()))
        .to_dict()
    )
    for cls in CLASS_ORDER:
        rows = np.flatnonzero(y.to_numpy() == cls)
        if len(rows) > max_per_class:
            rows = rng.choice(rows, max_per_class, replace=False)
        ax.scatter(
            X[x_col].iloc[rows],
            X[y_col].iloc[rows],
            s=10 if cls == "Benign" else 22,
            alpha=0.35 if cls == "Benign" else 0.8,
            color=CLASS_COLORS[cls],
            edgecolors="none",
            label=f"{cls} (n={(y == cls).sum():,}; {distinct[cls]:,} distinct points)",
        )
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel(f"{x_col} (symlog scale)")
    ax.set_ylabel(f"{y_col} (symlog scale)")
    ax.set_title(f"{y_col} against {x_col}, training set")
    ax.legend(loc="best", fontsize=8, markerscale=1.5)
    fig.tight_layout()
    return fig


def plot_scaling_comparison(
    raw: pd.Series, standard: np.ndarray, minmax: np.ndarray
) -> Figure:
    """Plot one feature raw, after StandardScaler and after MinMaxScaler.

    Both scalers are linear, so the distribution shape is unchanged; only the axis
    differs. The resulting range is printed under each panel: standardisation keeps
    outliers far from the centre, while min-max squeezes the bulk of the data into a
    tiny part of [0, 1] when one extreme value exists.

    Parameters
    ----------
    raw : pd.Series
        Raw values; its name becomes the figure title.
    standard : np.ndarray
        Values after StandardScaler fitted on the training set.
    minmax : np.ndarray
        Values after MinMaxScaler fitted on the training set.

    Returns
    -------
    Figure
        Three-panel histogram figure.

    """
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.8))
    panels = [
        (raw.to_numpy(), "Raw values"),
        (standard, "StandardScaler (mean 0, SD 1)"),
        (minmax, "MinMaxScaler (range 0 to 1)"),
    ]
    for ax, (values, title) in zip(axes, panels, strict=True):
        ax.hist(values, bins=60, color=INK_SECONDARY)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(
            f"min {values.min():,.3g}, median {np.median(values):,.3g}, "
            f"max {values.max():,.3g}",
            fontsize=8,
        )
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Flows (log scale)")
    fig.suptitle(raw.name, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_metric_bars(table: pd.DataFrame, metrics: dict[str, str]) -> Figure:
    """Plot every model's test-set score for each metric as horizontal bars.

    All scores are above 0.98, so bars from zero would look identical. Each axis
    starts just below the lowest score, the start is stated in the axis label, and
    each bar carries its exact value.

    Parameters
    ----------
    table : pd.DataFrame
        Models as index, one column per metric.
    metrics : dict[str, str]
        Metric column mapped to the panel title.

    Returns
    -------
    Figure
        One bar panel per metric.

    """
    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(4.0 * len(metrics), 0.36 * len(MODEL_ORDER) + 1.4),
        sharey=True,
    )
    axes = np.atleast_1d(axes)
    positions = np.arange(len(MODEL_ORDER))
    for ax, (metric, label) in zip(axes, metrics.items(), strict=True):
        values = table.reindex(MODEL_ORDER)[metric]
        start = np.floor((values.min() - (1 - values.min()) * 0.3) * 1000) / 1000
        ax.barh(positions, values - start, left=start, height=0.6, color=INK_SECONDARY)
        for pos, value in zip(positions, values, strict=True):
            ax.text(value, pos, f" {value:.4f}", va="center", fontsize=8)
        ax.set_xlim(start, 1 + (1 - start) * 0.35)
        # Three ticks from the axis start to 1.0: a score cannot exceed 1.
        ax.set_xticks(np.linspace(start, 1.0, 3))
        ax.ticklabel_format(axis="x", useOffset=False)
        ax.set_title(label)
        ax.set_xlabel(f"Test score (axis starts at {start:.3f})", fontsize=8)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(positions, MODEL_ORDER)
    axes[0].invert_yaxis()
    fig.tight_layout()
    return fig


def plot_learning_curves(curves: dict[str, pd.DataFrame], ncols: int = 4) -> Figure:
    """Plot training- and validation-fold macro F1 against training-set size.

    A large persistent gap means over-fitting, two low curves mean under-fitting, and
    two curves meeting near 1.0 mean more data would not help. Panels share the
    y-axis so models compare directly.

    Parameters
    ----------
    curves : dict[str, pd.DataFrame]
        Model name mapped to a table with train_flows, train_mean, train_std,
        valid_mean and valid_std.
    ncols : int
        Panels per row.

    Returns
    -------
    Figure
        One panel per model.

    """
    nrows = int(np.ceil(len(curves) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.4 * ncols, 2.7 * nrows), sharey=True, squeeze=False
    )
    low = min(
        min((c["valid_mean"] - c["valid_std"]).min(), c["train_mean"].min())
        for c in curves.values()
    )
    # The grid may have spare axes (hidden later), so zip stops early on purpose.
    for ax, (name, curve) in zip(axes.flat, curves.items(), strict=False):
        for column, ink, marker, label in (
            ("train", BASELINE_INK, "o", "Training folds"),
            ("valid", TUNED_INK, "D", "Validation folds"),
        ):
            ax.plot(
                curve["train_flows"],
                curve[f"{column}_mean"],
                marker=marker,
                color=ink,
                markersize=4,
                linewidth=1.2,
                label=label,
            )
            ax.fill_between(
                curve["train_flows"],
                curve[f"{column}_mean"] - curve[f"{column}_std"],
                np.minimum(curve[f"{column}_mean"] + curve[f"{column}_std"], 1.0),
                color=ink,
                alpha=0.12,
                linewidth=0,
            )
        ax.set_title(name, fontsize=10)
        ax.set_ylim(max(low - (1 - low) * 0.1, 0), 1.0 + (1 - low) * 0.05)
        ax.set_xlabel("Training flows", fontsize=8)
        ax.tick_params(labelsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Macro F1")
    for ax in list(axes.flat)[len(curves) :]:
        ax.set_visible(False)
    axes[0, 0].legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    return fig


def plot_decision_tree(pipeline, max_depth: int = 3) -> Figure:
    """Draw the fitted decision tree with scikit-learn's `plot_tree`.

    Thresholds are z-scores because the tree splits standardised inputs; the raw-unit
    rules are printed by `evaluation.tree_rules_in_original_units`.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted pipeline with "preprocess" and "model" steps.
    max_depth : int
        Number of levels to draw.

    Returns
    -------
    Figure
        Tree diagram.

    """
    from sklearn.tree import plot_tree

    model = pipeline.named_steps["model"]
    names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    fig, ax = plt.subplots(figsize=(13, 5.5))
    boxes = plot_tree(
        model,
        max_depth=max_depth,
        feature_names=names,
        class_names=list(model.classes_),
        filled=False,
        impurity=False,
        proportion=False,
        rounded=True,
        fontsize=7,
        ax=ax,
    )
    # The default plot_tree palette would not match the class colours used elsewhere,
    # so each node takes its majority-class colour, paler when the node is less pure.
    for box in boxes:
        text = box.get_text()
        if "class = " not in text:
            continue
        cls = text.rsplit("class = ", 1)[1].strip()
        counts = [
            float(v) for v in text.split("value = [", 1)[1].split("]", 1)[0].split(",")
        ]
        purity = max(counts) / sum(counts)
        # Blend with white, not transparency, so arrows behind a node stay hidden.
        weight = 0.25 + 0.5 * purity
        rgb = np.array(mpl.colors.to_rgb(CLASS_COLORS.get(cls, SURFACE)))
        box.get_bbox_patch().set_facecolor(tuple(1 - weight * (1 - rgb)))
    ax.set_title(
        f"Decision Tree (depth {model.get_depth()}, {model.get_n_leaves()} leaves): "
        f"first {max_depth} levels; "
        f"thresholds in standardised units; samples include the synthetic SMOTE flows"
    )
    fig.tight_layout()
    return fig


# --- Figures for association, class structure and generalisation ---

PROTOCOL_NAMES = {0: "0 (HOPOPT)", 6: "6 (TCP)", 17: "17 (UDP)"}


def plot_pearson_vs_spearman(pairs: pd.DataFrame, threshold: float = 0.7) -> Figure:
    """Plot |Spearman| against |Pearson| for every feature pair, raw and after symlog.

    Points far above the y = x line are pairs whose relationship is monotonic but not
    linear. If symlog suits the data, its points move towards the line.

    Parameters
    ----------
    pairs : pd.DataFrame
        Columns spearman, pearson_raw and pearson_symlog, one row per feature pair.
    threshold : float
        Reference cut-off drawn on both axes.

    Returns
    -------
    Figure
        Scatter plot.

    """
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    spearman = pairs["spearman"].abs()
    ax.scatter(
        pairs["pearson_raw"].abs(),
        spearman,
        s=6,
        alpha=0.35,
        color=INK_MUTED,
        edgecolors="none",
        label="Pearson on raw values",
    )
    ax.scatter(
        pairs["pearson_symlog"].abs(),
        spearman,
        s=6,
        alpha=0.35,
        color=INK,
        edgecolors="none",
        label="Pearson after symlog",
    )
    ax.plot(
        [0, 1],
        [0, 1],
        color=AXIS,
        linewidth=1,
        linestyle="--",
        label="y = x (equal measures)",
    )
    ax.axhline(threshold, color=GRID, linewidth=1)
    ax.axvline(threshold, color=GRID, linewidth=1)
    ax.text(
        threshold + 0.01,
        0.02,
        f"|r| = {threshold} (high-correlation cut-off)",
        fontsize=7,
        color=INK_SECONDARY,
    )
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("|Pearson r| (linear association)")
    ax.set_ylabel("|Spearman rho| (monotonic association)")
    ax.set_title(
        f"Pearson versus Spearman correlation\n"
        f"{len(pairs):,} feature pairs, training set"
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
        fontsize=7.5,
        markerscale=3,
        frameon=False,
    )
    fig.tight_layout()
    return fig


def plot_mosaic(counts: pd.DataFrame) -> Figure:
    """Plot a mosaic of Protocol (columns) by class (stacked tiles).

    Column width is proportional to the number of flows with that protocol and tile
    height to the class share within it, so tile area is proportional to its count.
    Tiles too thin to label (the 37 FTP flows) are labelled above their column.

    Parameters
    ----------
    counts : pd.DataFrame
        Flow counts with protocols as index and classes as columns.

    Returns
    -------
    Figure
        Mosaic plot.

    """
    counts = counts.reindex(
        columns=[
            c
            for c in ["Benign", "SSH-Bruteforce", "FTP-BruteForce"]
            if c in counts.columns
        ]
    )
    counts = counts.fillna(0)
    totals = counts.sum(axis=1)
    widths = totals / totals.sum()
    gap = 0.01
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    left = 0.0
    ticks, labels = [], []
    for protocol, row in counts.iterrows():
        width = float(widths.loc[protocol]) - gap
        bottom = 0.0
        thin: list[str] = []
        for cls, count in row.items():
            if count == 0:
                continue
            height = count / totals.loc[protocol]
            ax.add_patch(
                mpl.patches.Rectangle(
                    (left, bottom),
                    width,
                    height,
                    facecolor=CLASS_COLORS[cls],
                    edgecolor=SURFACE,
                    linewidth=1,
                )
            )
            text = f"{cls}\n{int(count):,} ({height:.1%})"
            if height >= 0.12 and width >= 0.12:
                ax.text(
                    left + width / 2,
                    bottom + height / 2,
                    text,
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=SURFACE,
                )
            elif width >= 0.12:
                thin.append(f"{cls}: {int(count):,} ({height:.2%})")
            bottom += height
        if thin:
            ax.text(
                left + width / 2,
                1.02,
                "\n".join(thin),
                ha="center",
                va="bottom",
                fontsize=7,
                color=INK,
            )
        ticks.append(left + width / 2)
        label = (
            f"{PROTOCOL_NAMES.get(int(protocol), str(protocol))}\n"
            f"n = {int(totals.loc[protocol]):,}"
        )
        # Too narrow for tile labels: state the composition under the column instead.
        if width < 0.12:
            label += "".join(
                f"\n{c}: {v / totals.loc[protocol]:.0%}"
                for c, v in row.items()
                if v > 0
            )
        labels.append(label)
        left += width + gap
    ax.set_xlim(0, left)
    ax.set_ylim(0, 1.18)
    ax.set_xticks(ticks, labels, fontsize=8)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Share of flows within the protocol")
    ax.set_xlabel("Protocol (column width proportional to number of flows)")
    ax.set_title("Mosaic plot of Protocol by class (training set)")
    handles = [
        mpl.patches.Patch(color=CLASS_COLORS[c], label=c)
        for c in CLASS_ORDER
        if c in counts.columns
    ]
    ax.legend(handles=handles, loc="upper right", ncol=3, fontsize=8, frameon=False)
    ax.grid(False)
    fig.tight_layout()
    return fig


def plot_pair_matrix(X: pd.DataFrame, y: pd.Series, columns: list[str]) -> Figure:
    """Plot a scatter matrix of a few features coloured by class, on symlog values.

    Meant for a subsample that keeps every FTP flow (see `eda.stratified_subsample`).
    The diagonal shows each feature's per-class histogram; rare classes are drawn
    last so benign points do not hide them.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Class labels aligned with `X`.
    columns : list[str]
        Features in the matrix.

    Returns
    -------
    Figure
        Pair plot.

    """
    from .features import symlog

    values = symlog(X[columns].astype(float))
    n = len(columns)
    fig, axes = plt.subplots(n, n, figsize=(2.3 * n, 2.3 * n))
    order = ["Benign", "SSH-Bruteforce", "FTP-BruteForce"]
    for i, row_col in enumerate(columns):
        for j, col_col in enumerate(columns):
            ax = axes[i, j]
            if i == j:
                column = values[col_col].to_numpy()
                bins = np.linspace(column.min(), column.max(), 31)
                ax.set_title(
                    "share of each class per bin", fontsize=6.5, color=INK_SECONDARY
                )
            for cls in order:
                mask = (y == cls).to_numpy()
                if i == j:
                    # Weights of 1/n per class make bar heights comparable across
                    # classes of very different sizes (37 FTP vs ~1,700 benign flows).
                    part = column[mask]
                    ax.hist(
                        part,
                        bins=bins,
                        color=CLASS_COLORS[cls],
                        alpha=0.6,
                        weights=np.full(len(part), 1 / max(len(part), 1)),
                    )
                else:
                    ax.scatter(
                        values[col_col].to_numpy()[mask],
                        values[row_col].to_numpy()[mask],
                        s=4 if cls == "Benign" else 10,
                        alpha=0.3 if cls == "Benign" else 0.8,
                        color=CLASS_COLORS[cls],
                        edgecolors="none",
                    )
            ax.tick_params(labelsize=6)
            if i == n - 1:
                ax.set_xlabel(f"symlog({col_col})", fontsize=7)
            if j == 0:
                ax.set_ylabel(f"symlog({row_col})", fontsize=7)
    counts = y.value_counts()
    handles = [
        mpl.patches.Patch(color=CLASS_COLORS[c], label=f"{c} (n={counts.get(c, 0):,})")
        for c in CLASS_ORDER
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.suptitle(
        f"Pair plot of {n} high-information features "
        f"({len(y):,}-flow training subsample)",
        y=1.03,
        fontsize=10,
    )
    fig.tight_layout()
    return fig


def plot_importance_pair(
    left: pd.Series, right: pd.Series, titles: tuple[str, str], top: int = 10
) -> Figure:
    """Plot the top impurity importances of two models side by side.

    A single tree concentrates its splits on a few columns, whereas a forest spreads
    importance over many correlated columns; the pairing makes that visible.

    Parameters
    ----------
    left, right : pd.Series
        Importance per feature for each model.
    titles : tuple[str, str]
        Panel titles.
    top : int
        Number of features per panel.

    Returns
    -------
    Figure
        Two-panel bar chart.

    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.34 * top + 1.4))
    for ax, series, title in zip(axes, (left, right), titles, strict=True):
        chosen = series.nlargest(top).sort_values()
        positions = np.arange(len(chosen))
        ax.barh(positions, chosen.to_numpy(), height=0.6, color=INK_SECONDARY)
        for pos, value in zip(positions, chosen.to_numpy(), strict=True):
            ax.text(
                value + chosen.max() * 0.01,
                pos,
                f"{value:.3f}",
                va="center",
                fontsize=7.5,
            )
        ax.set_yticks(positions, chosen.index, fontsize=8)
        ax.set_xlim(0, chosen.max() * 1.18)
        ax.set_xlabel("Impurity importance (share of total)")
        ax.set_title(f"{title}: top {top} features")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_unseen_day(table: pd.DataFrame) -> Figure:
    """Plot each model's behaviour on traffic from an unseen day (15 February 2018).

    Left: share of that day's benign flows raised as an attack (false alarms). Right:
    share of each unseen DoS attack labelled as some attack (FTP or SSH); the rest is
    labelled Benign and missed. The models never trained on DoS, so the right panel
    measures whether they react to attack-like traffic, not whether they name it.

    Parameters
    ----------
    table : pd.DataFrame
        One row per model, with a "benign false alarms" column and one
        "<attack> flagged" column per unseen attack.

    Returns
    -------
    Figure
        Two-panel bar chart.

    """
    models_ = list(table.index)
    attacks = [c for c in table.columns if c.endswith(" flagged")]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 0.42 * len(models_) + 1.6), sharey=True
    )
    positions = np.arange(len(models_))
    rate = table["benign false alarms"].to_numpy()
    left.barh(positions, rate, height=0.6, color=INK_SECONDARY)
    # Rates are tiny (a few flows in 20,000), so offsets and limits scale with them.
    span = max(float(rate.max()), 1e-4)
    for pos, value in zip(positions, rate, strict=True):
        left.text(value + span * 0.02, pos, f"{value:.3%}", va="center", fontsize=7.5)
    left.set_xlim(0, span * 1.25)
    left.set_yticks(positions, models_, fontsize=8)
    left.invert_yaxis()
    left.set_xlabel("Share of new-day benign flows flagged as an attack")
    left.set_title("False alarms on unseen benign traffic")
    left.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    inks = [INK, INK_MUTED]
    height = 0.8 / max(len(attacks), 1)
    for k, column in enumerate(attacks):
        offset = (k - (len(attacks) - 1) / 2) * height
        values = table[column].to_numpy()
        right.barh(
            positions + offset,
            values,
            height=height * 0.9,
            color=inks[k % len(inks)],
            label=column.removesuffix(" flagged").replace("DoS attacks-", "DoS "),
        )
        for pos, value in zip(positions + offset, values, strict=True):
            right.text(value + 0.01, pos, f"{value:.0%}", va="center", fontsize=7)
    right.set_xlim(0, 1.12)
    right.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    right.set_xlabel("Share of unseen attack flows flagged as an attack")
    right.set_title("Unseen DoS attacks raised as any attack")
    right.legend(loc="lower right", fontsize=8, frameon=False)
    for ax in (left, right):
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_neighbour_distance(
    curves: dict[str, np.ndarray], threshold: float = 1e-3
) -> Figure:
    """Plot each flow's distance to its nearest training flow as step histograms.

    One outline per set, with the train-to-train set as the yardstick; bars show the
    share of each set so sizes compare. A distance of exactly 0 cannot sit on a log
    axis, so it is drawn in the first bin (floor 1e-7).

    Parameters
    ----------
    curves : dict[str, np.ndarray]
        Set label mapped to its nearest-training-flow distances.
    threshold : float
        Reference distance drawn as a vertical line.

    Returns
    -------
    Figure
        Histogram figure on a log x-axis.

    """
    fig, ax = plt.subplots(figsize=(8, 4.2))
    floor = 1e-7
    bins = np.logspace(-7, 1, 33)
    for label, values in curves.items():
        values = np.maximum(np.asarray(values, dtype=float), floor)
        class_name = next((c for c in CLASS_ORDER if c in label), None)
        if class_name:
            color = CLASS_COLORS[class_name]
        else:
            color = INK if "train" in label else INK_MUTED
        style = (
            "--"
            if "train ↔ train" in label
            else ":"
            if label.startswith("15 Feb")
            else "-"
        )
        ax.hist(
            values,
            bins=bins,
            weights=np.full(len(values), 1 / len(values)),
            histtype="step",
            color=color,
            linestyle=style,
            linewidth=1.6,
            label=label,
        )
    ax.axvline(threshold, color=AXIS, linewidth=1)
    ax.text(threshold * 1.15, 0.02, f"{threshold:g}", color=INK_SECONDARY, fontsize=8)
    ax.set_xscale("log")
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    ax.set_xlabel(
        "Distance to the nearest training flow (k-NN feature space, log scale)"
    )
    ax.set_ylabel("Share of flows")
    ax.set_title("How close flows lie to the training set")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    return fig
