"""
Create example figure for rainflow counting
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rainflow
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D


SCRIPTS = Path(__file__).resolve().parent.parent
ROOT = SCRIPTS.parent

sys.path.insert(0, str(SCRIPTS))
import old_revisions.Build_figures_rev2 as figs    # shared style, colours and save_fig

CYCLE_CMAP = LinearSegmentedColormap.from_list("depth", ["#c9e6c9", figs.COLORS["cycle"], "#003d00"])

def example_profile() -> pd.Series:
    turning = [10, 80, 50, 70, 20, 90]
    soc = np.concatenate([np.linspace(a, b, 8, endpoint=False) for a, b in zip(turning[:-1], turning[1:])]
                         + [[turning[-1]]])
    return pd.Series(soc, index=pd.RangeIndex(len(soc), name="step"))


def plot(soc: pd.Series, cycles: pd.DataFrame, title: str, outdir: Path, name: str) -> None:
    fig, (ax, ax_sc) = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[2.2, 1])
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    norm = Normalize(vmin=0, vmax=max(cycles["dod"].max(), 1))
    x = soc.index
 
    # Profile in gray, then the cycles on top: deepest first so nested shallow ones stay visible
    ax.plot(x, soc.values, color=figs.COLORS["limit"], lw=1, zorder=1)
    for k, c in enumerate(cycles.sort_values("dod", ascending=False).itertuples()):
        seg = slice(int(c.i_start), int(c.i_end) + 1)
        ax.plot(x[seg], soc.values[seg], color=CYCLE_CMAP(norm(c.dod)),
                lw=2.5, ls="-" if c.count == 1 else "--", zorder=2 + k, solid_capstyle="round")
 
    ax.set_xlabel("Time step")
    ax.set_ylabel("SOC (%)")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, 100)
 
    # Depth against mean SOC
    full, half = cycles[cycles["count"] == 1], cycles[cycles["count"] < 1]
    ax_sc.scatter(full["mean"], full["dod"], c=full["dod"], cmap=CYCLE_CMAP, norm=norm,
                  s=36, edgecolors=figs.COLORS["ink"], linewidths=0.4, zorder=3)
    ax_sc.scatter(half["mean"], half["dod"], facecolors="none", edgecolors=CYCLE_CMAP(norm(half["dod"])),
                  s=36, linewidths=1.2, zorder=3)
    ax_sc.set_xlabel("Mean SOC (%)")
    ax_sc.set_ylabel("Depth of discharge (%)")
    ax_sc.set_xlim(0, 100)
    ax_sc.set_ylim(0, max(cycles["dod"].max() * 1.1, 5))
    mid = CYCLE_CMAP(0.6)
    ax_sc.legend(handles=[
        Line2D([], [], ls="", marker="o", markerfacecolor=mid, markeredgecolor=figs.COLORS["ink"],
               markeredgewidth=0.4, label="Full cycle"),
        Line2D([], [], ls="", marker="o", markerfacecolor="none", markeredgecolor=mid,
               markeredgewidth=1.2, label="Half cycle")], loc="upper left")
 
    n_full, n_half = int((cycles["count"] == 1).sum()), int((cycles["count"] < 1).sum())
    ax_sc.set_title(f"{n_full} full and {n_half} half cycles", loc="left", fontsize=10)
 
    fig.tight_layout()
    figs.save_fig(fig, outdir, name)
    print(f"Saved {name}.pdf and {name}.png in {outdir}")


def extract(soc: pd.Series) -> pd.DataFrame:
    rows = [{"dod": rng, "mean": mean, "count": count, "i_start": i0, "i_end": i1}
            for rng, mean, count, i0, i1 in rainflow.extract_cycles(soc.to_numpy())]
    return pd.DataFrame(rows, columns=["dod", "mean", "count", "i_start", "i_end"])


def main() -> None:
    soc = example_profile()
    cycles = extract(soc)
    print(cycles.round(2).to_string(index=False))
    plot(soc, cycles, "Rainflow counting of an SOC profile", ROOT / "Figures", "rainflow_example")

if __name__ == "__main__":
    main()
