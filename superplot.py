"""SuperPlots (Lord et al. 2020, J Cell Biol 219:e202001064): every cell as a small dot, each larva's median as a
large marker, and each group's mean of larva medians ± SEM, so the larva, not the cell, is the unit of replication.

Text is in English, as figures go into papers. Each larva has its own column of dots inside its group, labelled
with its name, so larvae are told apart by position, not by colour.
"""
import numpy as np

# Validated categorical slots 1-3 (dataviz reference palette); more groups share the first colour
_GROUP_COLOURS = ("#257de0", "#f47230", "#00b894")
_INK, _MUTED, _GRID = "#191919", "#666666", "#e6e6e6"
_UNGROUPED = "Ungrouped"


def _identified(cells):
    """Per-cell table with blank larvae replaced by their image (each image counts once) and blank groups by
    "Ungrouped"."""
    image = cells["series"].fillna(cells["filename"]) if "series" in cells else cells["filename"]
    group = cells["group"].astype(object)
    larva = cells["larva"].astype(object)
    return cells.assign(
        group=group.where(group.notna() & (group != ""), _UNGROUPED).astype(str),
        larva=larva.where(larva.notna() & (larva != ""), image).astype(str),
    )


def larva_table(cells, metrics):
    """One row per larva: group, larva, n_cells and the median of each metric; in upload order, ungrouped last."""
    df = _identified(cells)
    by = df.groupby(["group", "larva"], sort=False)
    table = by.size().rename("n_cells").to_frame().join(by[list(metrics)].median().add_prefix("median_")).reset_index()
    return table.sort_values("group", key=lambda g: g == _UNGROUPED, kind="stable", ignore_index=True)


def _pyplot():
    """matplotlib.pyplot, imported on the first plot (not at app start: ~18 MB)."""
    import matplotlib
    matplotlib.use("Agg")  # no display: render to files only
    import matplotlib.pyplot as plt
    return plt


def superplot(cells, metric, label, path):
    """Save a SuperPlot of one per-cell metric (a column of the per-cell table) to path."""
    plt = _pyplot()
    larvae, cells = larva_table(cells, [metric]), _identified(cells)
    groups = list(larvae["group"].unique())
    width = max(2.2 + 1.4 * len(groups) + 0.25 * len(larvae), 4.0)
    fig, ax = plt.subplots(figsize=(width, 4.2), dpi=200)
    rng = np.random.default_rng(0)  # same jitter every run
    ticks = []
    for gi, group in enumerate(groups):
        colour = _GROUP_COLOURS[gi] if len(groups) <= len(_GROUP_COLOURS) else _GROUP_COLOURS[0]
        rows = larvae[larvae["group"] == group].reset_index(drop=True)
        step = 0.7 / max(len(rows), 1)
        for li, row in rows.iterrows():
            x = gi - 0.35 + step * (li + 0.5)
            values = cells.loc[(cells["group"] == group) & (cells["larva"] == row["larva"]), metric].dropna()
            ax.scatter(x + rng.uniform(-step / 3, step / 3, len(values)), values, s=6, color=colour, alpha=0.3, lw=0)
            ax.scatter(x, row[f"median_{metric}"], s=60, color=colour, edgecolor="white", lw=1.5, zorder=3)
            ax.text(x, 1.0, row["larva"], transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=6.5, color=_MUTED)
        medians = rows[f"median_{metric}"].dropna()
        if len(medians):
            ax.hlines(medians.mean(), gi - 0.3, gi + 0.3, color=_INK, lw=1.5, zorder=2)
        if len(medians) > 1:
            ax.errorbar(gi, medians.mean(), yerr=medians.std(ddof=1) / np.sqrt(len(medians)),
                        color=_INK, capsize=5, lw=1, zorder=4)
        ticks.append(f"{group}\nlarvae: {len(rows)} · cells: {int(rows['n_cells'].sum())}")
    ax.set_xticks(range(len(groups)), ticks, fontsize=8)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel(label, fontsize=9, color=_INK)
    ax.tick_params(colors=_MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_MUTED)
    ax.grid(axis="y", color=_GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Dots: cells · circles: larva medians (larva above) · bar: mean of larva medians ± SEM",
                 loc="left", fontsize=7.5, color=_MUTED, pad=14)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)
