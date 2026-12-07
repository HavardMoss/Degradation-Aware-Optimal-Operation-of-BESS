"""
Figures for the battery optimisation.

make_plots(runs, dt, cfg, outdir)
    runs = {"Degradation-ignorant": (df, tracker), "Degradation-aware": (df, tracker)}
    Every figure shows all strategies in runs, with the colour following the strategy.
    Degradation results (SOH, damage, degradation cost, net value, lifetime) always come from
    the degradation model (DegradationTracker), valued at the same EUR per f_d for every
    strategy. The only exception is degradation_cost_check, which exists to compare the
    optimiser's linearized penalty with the degradation model.

cfg is the original CONFIG (nominal capacity). SOC is shown in % of the capacity the optimiser
used at each step (column "capacity_mwh" when the SOH is tracked), so it stays correct as the
battery fades.
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import Battery_degradation_rev2 as degradation


# --------------------------------------------------------------------------
# region Style
# --------------------------------------------------------------------------
COLORS = {
    "price": "#52514e",         # neutral gray-ink
    "charge": "#2a78d6",        # blue
    "discharge": "#eb6834",     # orange
    "soc": "#1baf7a",           # aqua
    "profit": "#6250d6",        # violet (revenue)
    "deg_cost": "#e87ba4",      # magenta (degradation cost)
    "net": "#0b0b0b",           # ink (net = revenue - degradation cost)
    "calendar": "#eda100",      # yellow (calendar ageing)
    "cycle": "#008300",         # green (cycle ageing)
    "limit": "#9a9994",         # SOC / power / EOL limit lines
    "ink": "#0b0b0b",
}
# Strategies in the comparison figures, fixed order (colour follows the strategy, not its rank)
STRATEGY_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]

plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e4e3df",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "lines.linewidth": 2,
})


def save_fig(fig: plt.Figure, outdir: Path, name: str) -> None:
    """Save a figure as both PDF (vector, for LaTeX) and PNG."""
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(outdir / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def date_axis(ax, index: pd.DatetimeIndex) -> None:
    locator = mdates.AutoDateLocator(tz=index.tz)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=index.tz))
    ax.set_xlim(index[0], index[-1])


def end_label(ax, x, y, text: str) -> None:
    """Value label at the end of a line, in ink (the legend carries the colour)."""
    ax.annotate(text, xy=(x, y), xytext=(4, 0), textcoords="offset points",
                va="center", ha="left", fontsize="medium", color=COLORS["ink"])


def capacity_series(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """Capacity used at each step: the faded capacity if tracked, otherwise the nominal one."""
    if "capacity_mwh" in df.columns:
        return df["capacity_mwh"]
    return pd.Series(cfg["capacity_mwh"], index=df.index)


def soc_percent(df: pd.DataFrame, cfg: dict) -> pd.Series:
    return 100 * df["soc_mwh"] / capacity_series(df, cfg)


def soh_log(tracker, start) -> pd.DataFrame:
    """Tracker history with a first row at the start of the run (SOH before any operation)."""
    log = tracker.history()
    first = pd.DataFrame({"capacity_mwh": [np.nan], "f_cal": [0.0], "f_cyc": [0.0],
                          "f_d": [tracker.f_d0], "soh": [1 - float(degradation.capacity_loss(tracker.f_d0))],
                          "efc": [0.0]}, index=pd.DatetimeIndex([start], name=log.index.name))
    return pd.concat([first, log])


def cost_per_fd(cfg: dict) -> float:
    """EUR per unit of linearised degradation f_d, the same price the optimiser uses."""
    deg = cfg["degradation"]
    nominal = cfg.get("nominal_capacity_mwh", cfg["capacity_mwh"])
    return deg["battery_cost_eur_per_mwh"] * nominal / degradation.f_d_from_soh(deg["eol_soh"])
# endregion


# --------------------------------------------------------------------------
# region Helpers for several runs
# --------------------------------------------------------------------------
def strategy_colors(runs: dict) -> dict:
    """Colour follows the strategy name, so a strategy keeps its colour in every figure,
    also when it is plotted alone. Unknown names take the remaining colours in order."""
    fixed = {"Degradation-ignorant": STRATEGY_COLORS[0], "Degradation-aware": STRATEGY_COLORS[1]}
    spare = iter(STRATEGY_COLORS[2:])
    return {name: fixed.get(name) or next(spare) for name in runs}


def has_trackers(runs: dict) -> bool:
    return all(tracker is not None for _, tracker in runs.values())


def degradation_cost_series(df: pd.DataFrame, tracker, cfg: dict) -> pd.Series:
    """Cumulative degradation cost assessed by the degradation model (tracker), in EUR,
    at the start of the run and at the end of every committed day."""
    log = soh_log(tracker, df.index[0])
    return (log["f_d"] - tracker.f_d0) * cost_per_fd(cfg)


def label_ends(ax, items: list, min_gap: float = 0.07) -> None:
    """Value labels at the end of lines, in ink, nudged apart so close values do not overlap.
    items: [(x, y, text), ...]. Call after everything is plotted (uses the final y-limits)."""
    lo, hi = ax.get_ylim()
    last = -np.inf
    for x, y, text in sorted(items, key=lambda t: t[1]):
        y_txt = max(y, last + min_gap * (hi - lo))
        last = y_txt
        ax.annotate(text, xy=(x, y_txt), xytext=(4, 0), textcoords="offset points",
                    va="center", ha="left", fontsize="medium", color=COLORS["ink"],
                    annotation_clip=False)


def month_axis(ax, months: pd.DatetimeIndex) -> None:
    ax.set_xticks(range(len(months)), months.strftime("%b"))
    ax.grid(axis="x", visible=False)
# endregion


# --------------------------------------------------------------------------
# region Operation
# --------------------------------------------------------------------------
def plot_operation(runs: dict, cfg: dict, outdir: Path, name: str, title: str,
                   start=None, end=None) -> None:
    """Full resolution: price, one power panel per strategy, and the SOC of all strategies."""
    colors = strategy_colors(runs)
    data = {n: (df.loc[start:end] if start is not None else df) for n, (df, _) in runs.items()}
    first = next(iter(data.values()))
    if first.empty:
        return
    n = len(data)
    fig, axes = plt.subplots(n + 2, 1, figsize=(10, 2.2 * (n + 2)), sharex=True)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")

    ax_p = axes[0]
    ax_p.step(first.index, first["price"], where="post", color=COLORS["price"], lw=1.2)
    ax_p.set_ylabel("EUR/MWh")
    ax_p.set_title("Spot price", loc="left")

    p_max = max(cfg["p_discharge_max_mw"], cfg["p_charge_max_mw"])
    for ax, (strategy, df) in zip(axes[1:n + 1], data.items()):
        ax.fill_between(df.index, 0, df["discharge_mw"], step="post", color=colors[strategy], lw=0)
        ax.fill_between(df.index, 0, -df["charge_mw"], step="post", color=colors[strategy],
                        alpha=0.45, lw=0)
        ax.axhline(0, color=COLORS["ink"], lw=0.8)
        ax.set_ylim(-1.15 * p_max, 1.15 * p_max)
        ax.set_ylabel("MW")
        ax.set_title(f"{strategy}: power (discharge +, charge −)", loc="left")

    ax_soc = axes[-1]
    for strategy, df in data.items():
        ax_soc.step(df.index, soc_percent(df, cfg), where="post", color=colors[strategy],
                    lw=2.6 if strategy == next(iter(data)) else 1.2, label=strategy)
    for lim in (cfg["soc_min_frac"], cfg["soc_max_frac"]):
        ax_soc.axhline(100 * lim, color=COLORS["limit"], lw=0.8, ls="--")
    ax_soc.set_ylim(-5, 105)
    ax_soc.set_ylabel("SOC [%]")
    ax_soc.set_title("State of charge (% of current capacity)", loc="left")
    ax_soc.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=n)

    date_axis(ax_soc, first.index)
    fig.tight_layout()
    save_fig(fig, outdir, name)


def plot_operation_daily(runs: dict, dt: float, cfg: dict, outdir: Path) -> None:
    """Whole period per day: price (mean and min-max), energy discharged and mean SOC per strategy."""
    colors = strategy_colors(runs)
    first = next(iter(runs.values()))[0]
    price = first["price"].resample("D")

    fig, (ax_p, ax_e, ax_soc) = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    fig.suptitle(f"Battery operation {first.index[0]:%d %b %Y} – {first.index[-1]:%d %b %Y}",
                 x=0.01, ha="left", fontweight="bold")

    ax_p.fill_between(price.mean().index, price.min(), price.max(), color=COLORS["price"],
                      alpha=0.2, lw=0, label="Daily min–max")
    ax_p.plot(price.mean().index, price.mean(), color=COLORS["price"], lw=1.4, label="Daily mean")
    ax_p.set_ylabel("EUR/MWh")
    ax_p.set_title("Spot price", loc="left")
    ax_p.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2)

    for strategy, (df, _) in runs.items():
        daily_dis = (df["discharge_mw"] * dt).resample("D").sum()
        ax_e.plot(daily_dis.index, daily_dis, color=colors[strategy], lw=1.2, label=strategy)
        soc = soc_percent(df, cfg).resample("D").mean()
        ax_soc.plot(soc.index, soc, color=colors[strategy], lw=1.2, label=strategy)
    ax_e.set_ylabel("MWh/day")
    ax_e.set_title("Energy discharged per day", loc="left")
    ax_e.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=len(runs))
    for lim in (cfg["soc_min_frac"], cfg["soc_max_frac"]):
        ax_soc.axhline(100 * lim, color=COLORS["limit"], lw=0.8, ls="--")
    ax_soc.set_ylim(-5, 105)
    ax_soc.set_ylabel("SOC [%]")
    ax_soc.set_title("Daily mean state of charge", loc="left")

    date_axis(ax_soc, first.index)
    fig.tight_layout()
    save_fig(fig, outdir, "timeseries_full_period")


def plot_daily_profile(runs: dict, outdir: Path) -> None:
    """Average price, and average battery power of each strategy, by time of day."""
    colors = strategy_colors(runs)
    first = next(iter(runs.values()))[0]
    tod = lambda d: d.index.hour + d.index.minute / 60

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    price = first["price"].groupby(tod(first)).mean()
    ax1.step(price.index, price, where="post", color=COLORS["price"], lw=1.6)
    ax1.set_ylabel("EUR/MWh")
    ax1.set_title("Average spot price by time of day", loc="left", fontweight="bold")

    for strategy, (df, _) in runs.items():
        power = df["net_grid_mw"].groupby(tod(df)).mean()
        ax2.step(power.index, power, where="post", color=colors[strategy], lw=1.6, label=strategy)
    ax2.axhline(0, color=COLORS["ink"], lw=0.8)
    ax2.set_ylabel("MW")
    ax2.set_title("Average battery power by time of day (discharge +, charge −)",
                  loc="left", fontweight="bold")
    ax1.legend(*ax2.get_legend_handles_labels(), loc="upper left")
    ax2.set_xlabel("Hour of day")
    ax2.set_xticks(range(0, 25, 3))
    ax2.set_xlim(0, 24)

    fig.tight_layout()
    save_fig(fig, outdir, "average_daily_profile")


def plot_soc_distribution(runs: dict, cfg: dict, outdir: Path) -> None:
    """Share of time spent in each SOC band, per strategy."""
    colors = strategy_colors(runs)
    lo, hi = 100 * cfg["soc_min_frac"], 100 * cfg["soc_max_frac"]
    bins = np.linspace(lo, hi, 17)                     # 5 %-points wide for a 10-90 % window
    centers = (bins[:-1] + bins[1:]) / 2
    w = (bins[1] - bins[0]) * 0.85 / len(runs)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, (strategy, (df, _)) in enumerate(runs.items()):
        soc = soc_percent(df, cfg).clip(lo, hi)        # rounding can put the limits a hair outside
        share, _ = np.histogram(soc, bins=bins)
        x = centers + (i - (len(runs) - 1) / 2) * w
        ax.bar(x, 100 * share / share.sum(), width=w * 0.95, color=colors[strategy], label=strategy)
    ax.set_xlim(lo, hi)
    ax.set_xticks(bins[::2])
    ax.set_xlabel("SOC [%]")
    ax.set_ylabel("Share of time [%]")
    ax.set_title("SOC distribution", loc="left", fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save_fig(fig, outdir, "soc_distribution")
# endregion


# --------------------------------------------------------------------------
# region Economics (degradation cost from the degradation model)
# --------------------------------------------------------------------------
def plot_cumulative(runs: dict, cfg: dict, outdir: Path) -> None:
    """Cumulative revenue, degradation cost and net value, one panel each, all strategies.
    The degradation cost is the tracker's damage valued at the same EUR per f_d for every
    strategy, so the degradation-ignorant strategy gets a cost and net value too."""
    colors = strategy_colors(runs)
    tracked = has_trackers(runs)
    panels = ["Revenue", "Degradation cost", "Net value"] if tracked else ["Revenue"]

    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.8 * len(panels)), sharex=True,
                             squeeze=False)
    axes = dict(zip(panels, axes[:, 0]))
    ends = {p: [] for p in panels}
    for strategy, (df, tracker) in runs.items():
        revenue = df["cashflow"].cumsum()
        series = {"Revenue": revenue}
        if tracked:
            cost = degradation_cost_series(df, tracker, cfg)
            series["Degradation cost"] = cost
            series["Net value"] = revenue.reindex(cost.index, method="ffill").fillna(0) - cost
        for panel, s in series.items():
            axes[panel].plot(s.index, s, color=colors[strategy], label=strategy)
            ends[panel].append((s.index[-1], s.iloc[-1], f"{s.iloc[-1]:,.0f} EUR"))

    for panel, ax in axes.items():
        ax.axhline(0, color=COLORS["ink"], lw=0.8)
        ax.set_ylabel("EUR")
        ax.set_title(f"Cumulative {panel.lower()}", loc="left", fontweight="bold")
        label_ends(ax, ends[panel])
    axes["Revenue"].legend(loc="upper left")
    first = next(iter(runs.values()))[0]
    date_axis(list(axes.values())[-1], first.index)
    fig.tight_layout()
    save_fig(fig, outdir, "cumulative_value")


def plot_monthly(runs: dict, dt: float, cfg: dict, outdir: Path) -> None:
    """Per month and strategy: revenue, degradation cost (degradation model) and energy discharged."""
    colors = strategy_colors(runs)
    tracked = has_trackers(runs)
    rows = {}
    for strategy, (df, tracker) in runs.items():
        m = pd.DataFrame({"Revenue [EUR]": df["cashflow"],
                          "Energy discharged [MWh]": df["discharge_mw"] * dt}).resample("MS").sum()
        if tracked:
            cost = degradation_cost_series(df, tracker, cfg)
            m["Degradation cost [EUR]"] = cost.diff().fillna(0).resample("MS").sum().reindex(m.index, fill_value=0)
        rows[strategy] = m
    metrics = ["Revenue [EUR]"] + (["Degradation cost [EUR]"] if tracked else []) + ["Energy discharged [MWh]"]
    months = next(iter(rows.values())).index

    fig, axes = plt.subplots(len(metrics), 1, figsize=(10, 2.6 * len(metrics)), sharex=True)
    w = 0.8 / len(runs)
    for ax, metric in zip(axes, metrics):
        for i, (strategy, m) in enumerate(rows.items()):
            x = np.arange(len(months)) + (i - (len(runs) - 1) / 2) * w
            ax.bar(x, m[metric].reindex(months, fill_value=0), width=w * 0.95,
                   color=colors[strategy], label=strategy)
        ax.axhline(0, color=COLORS["ink"], lw=0.8)
        ax.set_ylabel(metric.split(" [")[1].rstrip("]"))
        ax.set_title(f"Monthly {metric.split(' [')[0].lower()}", loc="left", fontweight="bold")
        month_axis(ax, months)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=len(runs))
    fig.tight_layout()
    save_fig(fig, outdir, "monthly")


def plot_economics(summary: pd.DataFrame, runs: dict, outdir: Path) -> None:
    """Revenue, degradation cost and net value, and projected lifetime, per strategy."""
    colors = strategy_colors(runs)
    names = list(summary.index)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[2, 1])
    metrics = [("revenue_eur", "Revenue"), ("degradation_cost_eur", "Degradation cost"),
               ("net_value_eur", "Net value")]
    w = 0.8 / len(names)
    for i, name in enumerate(names):
        x = np.arange(len(metrics)) + (i - (len(names) - 1) / 2) * w
        vals = [summary.loc[name, m] for m, _ in metrics]
        bars = ax1.bar(x, vals, width=w * 0.95, color=colors[name], label=name)
        ax1.bar_label(bars, labels=[f"{v:,.0f}" for v in vals], fontsize="small", padding=2)
    ax1.margins(y=0.15)
    ax1.set_xticks(range(len(metrics)), [lbl for _, lbl in metrics])
    ax1.axhline(0, color=COLORS["ink"], lw=0.8)
    ax1.set_ylabel("EUR over the simulated period")
    ax1.set_title("Revenue, degradation cost and net value", loc="left", fontweight="bold")
    ax1.legend(loc="upper right")

    life = summary["projected_life_years"]
    bars = ax2.bar(range(len(names)), life, width=0.6, color=[colors[n] for n in names])
    ax2.bar_label(bars, labels=[f"{v:.1f} y" for v in life], fontsize="small", padding=2)
    ax2.set_xticks(range(len(names)), names, rotation=15, ha="right")
    ax2.set_ylabel("Years to end of life")
    ax2.set_title("Projected lifetime", loc="left", fontweight="bold")
    for ax in (ax1, ax2):
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save_fig(fig, outdir, "comparison_economics")
# endregion


# --------------------------------------------------------------------------
# region Degradation (degradation model)
# --------------------------------------------------------------------------
def plot_soh(runs: dict, cfg: dict, outdir: Path) -> None:
    """SOH over time and SOH against equivalent full cycles, all strategies."""
    colors = strategy_colors(runs)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ends = []
    for strategy, (df, tracker) in runs.items():
        log = soh_log(tracker, df.index[0])
        ax1.plot(log.index, 100 * log["soh"], color=colors[strategy], label=strategy)
        ax2.plot(log["efc"], 100 * log["soh"], color=colors[strategy], label=strategy)
        ends.append((log.index[-1], 100 * log["soh"].iloc[-1], f"{100 * log['soh'].iloc[-1]:.2f} %"))
    ax1.set_ylabel("SOH [%]")
    ax1.set_title("State of health over time", loc="left", fontweight="bold")
    date_axis(ax1, log.index)
    label_ends(ax1, ends)
    ax1.legend(loc="lower left")
    ax2.set_xlabel("Equivalent full cycles")
    ax2.set_ylabel("SOH [%]")
    ax2.set_title("SOH vs equivalent full cycles", loc="left", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, outdir, "comparison_soh")


def plot_damage_by_type(runs: dict, outdir: Path) -> None:
    """Accumulated calendar and cycle damage, one panel per strategy on a shared scale."""
    fig, axes = plt.subplots(1, len(runs), figsize=(5.5 * len(runs), 3.8), sharey=True,
                             squeeze=False)
    for ax, (strategy, (df, tracker)) in zip(axes[0], runs.items()):
        log = soh_log(tracker, df.index[0])
        ax.stackplot(log.index, log["f_cal"], log["f_cyc"],
                     colors=[COLORS["calendar"], COLORS["cycle"]],
                     labels=["Calendar aging", "Cycle aging"], edgecolor="white", linewidth=1)
        total = log["f_cal"].iloc[-1] + log["f_cyc"].iloc[-1]
        share_cal = log["f_cal"].iloc[-1] / total if total > 0 else np.nan
        end_label(ax, log.index[-1], log["f_cal"].iloc[-1] / 2, f"{100 * share_cal:.0f} %")
        end_label(ax, log.index[-1], log["f_cal"].iloc[-1] + log["f_cyc"].iloc[-1] / 2,
                  f"{100 * (1 - share_cal):.0f} %")
        ax.set_title(strategy, loc="left", fontweight="bold")
        date_axis(ax, log.index)
    axes[0, 0].set_ylabel("Linearized degradation $f_d$ [-]")
    axes[0, 0].legend(loc="upper left")
    fig.tight_layout()
    save_fig(fig, outdir, "damage_by_type")


def plot_cycles(runs: dict, outdir: Path) -> None:
    """Rainflow cycles by depth: number of cycles, and share of the cycle damage, per strategy."""
    colors = strategy_colors(runs)
    bins = np.linspace(0, 1, 21)
    centers = 100 * (bins[:-1] + bins[1:]) / 2
    w = 100 * (bins[1] - bins[0]) * 0.85 / len(runs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, (strategy, (_, tracker)) in enumerate(runs.items()):
        cyc = tracker.cycles
        cyc = cyc[cyc["dod"] > 0.01]    # remove rounding noise (cycles below 1 % DoD)
        if cyc.empty:
            continue
        which = np.clip(np.digitize(cyc["dod"], bins) - 1, 0, len(bins) - 2)
        by_bin = pd.DataFrame({"cycles": cyc["count"].groupby(which).sum(),
                               "damage": cyc["damage"].groupby(which).sum()}
                              ).reindex(range(len(bins) - 1), fill_value=0)
        x = centers + (i - (len(runs) - 1) / 2) * w
        ax1.bar(x, by_bin["cycles"], width=w * 0.95, color=colors[strategy], label=strategy)
        ax2.bar(x, 100 * by_bin["damage"] / by_bin["damage"].sum(), width=w * 0.95,
                color=colors[strategy], label=strategy)
    ax1.set_ylabel("Number of cycles")
    ax1.set_title("Rainflow cycles by depth", loc="left", fontweight="bold")
    ax2.set_ylabel("Share of cycle damage [%]")
    ax2.set_title("Cycle damage by depth", loc="left", fontweight="bold")
    ax1.legend(loc="upper right")
    for ax in (ax1, ax2):
        ax.set_xlim(0, 100)
        ax.set_xlabel("Depth of discharge [%]")
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save_fig(fig, outdir, "rainflow_cycles")
# endregion


# --------------------------------------------------------------------------
# region Model check: optimiser penalty against the degradation model
# --------------------------------------------------------------------------
# The only figure that shows the optimiser's own (linearized) cost: it exists to check that
# cost against the degradation model, so it is made for the strategy that has penalties.
def plot_degradation_cost_check(df: pd.DataFrame, log: pd.DataFrame, cfg: dict, outdir: Path) -> None:
    """What Pyomo 'sees' against what the tracker calculates afterwards, both in EUR
    (tracker damage valued at the same cost per f_d). One panel per ageing type."""
    if not {"deg_cost_cal", "deg_cost_cycle"} & set(df.columns):
        return
    price = cost_per_fd(cfg)
    pairs = [("deg_cost_cal", "f_cal", "Calendar ageing", COLORS["calendar"]),
             ("deg_cost_cycle", "f_cyc", "Cycle ageing", COLORS["cycle"])]
    pairs = [p for p in pairs if p[0] in df.columns]

    fig, axes = plt.subplots(len(pairs), 1, figsize=(10, 3.2 * len(pairs)), sharex=True, squeeze=False)
    for ax, (col, f_col, title, color) in zip(axes[:, 0], pairs):
        opt = df[col].cumsum().loc[log.index]
        trk = log[f_col] * price
        ax.plot(log.index, opt, color=color, label="Optimiser (linearized penalty)")
        ax.plot(log.index, trk, color=COLORS["ink"], ls="--", lw=1.6, label="Degradation model")
        gap = 100 * (opt.iloc[-1] / trk.iloc[-1] - 1) if trk.iloc[-1] > 0 else np.nan
        gap = 0.0 if abs(gap) < 0.05 else gap
        end_label(ax, log.index[-1], trk.iloc[-1], f"{gap:+.1f} %")
        ax.set_ylabel("Cumulative cost [EUR]")
        ax.set_title(f"{title}: predicted vs assessed degradation cost",
                     loc="left", fontweight="bold")
        ax.legend(loc="upper left")
    date_axis(axes[-1, 0], log.index)
    fig.tight_layout()
    save_fig(fig, outdir, "degradation_cost_check")


# endregion


# --------------------------------------------------------------------------
# region Summary
# --------------------------------------------------------------------------
def strategy_summary(runs: dict, dt: float, cfg: dict) -> pd.DataFrame:
    """One row per strategy. Degradation cost is the tracker's damage valued at the same
    EUR per f_d for every strategy, so the comparison is fair even for a run without penalty.
    Lifetime: years until f_d reaches its end-of-life value if the simulated period repeats
    (f_d grows linearly with operation; the SEI nonlinearity is already in f_d at EOL)."""
    price = cost_per_fd(cfg)
    f_eol = degradation.f_d_from_soh(cfg["degradation"]["eol_soh"])
    rows = []
    for name, (df, tracker) in runs.items():
        log = tracker.history()
        years = (df.index[-1] - df.index[0] + pd.Timedelta(hours=dt)) / pd.Timedelta(days=365.25)
        damage = tracker.f_cal + tracker.f_cyc
        cyc = tracker.cycles
        real = cyc[cyc["dod"] > 0.01]       # without rounding noise
        deep = real[real["dod"] > 0.70]
        rows.append({
            "strategy": name,
            "revenue_eur": df["cashflow"].sum(),
            "degradation_cost_eur": damage * price,
            "net_value_eur": df["cashflow"].sum() - damage * price,
            "soh_end_pct": 100 * tracker.soh,
            "efc": log["efc"].iloc[-1],
            "discharged_mwh": df["discharge_mw"].sum() * dt,
            "calendar_share_pct": 100 * tracker.f_cal / damage if damage > 0 else np.nan,
            "projected_life_years": (f_eol - tracker.f_d0) / (damage / years) if damage > 0 else np.nan,
            "n_cycles": real["count"].sum(),
            "deep_cycle_share_pct": 100 * deep["count"].sum() / real["count"].sum(),
            "deep_damage_share_pct": 100 * deep["damage"].sum() / cyc["damage"].sum(),
            "noise_damage_pct": 100 * (1 - real["damage"].sum() / cyc["damage"].sum()),
        })
    return pd.DataFrame(rows).set_index("strategy")
# endregion


# --------------------------------------------------------------------------
# region Make all
# --------------------------------------------------------------------------
def make_plots(runs: dict, dt: float, cfg: dict, outdir: Path) -> pd.DataFrame | None:
    """All figures, each showing every strategy in runs.
    runs: {"Degradation-ignorant": (df, tracker), "Degradation-aware": (df, tracker)}, in a fixed
    order (it decides the colours). A run may also stand alone (e.g. perfect foresight).
    Degradation figures and costs come from the degradation model (tracker) and are only made
    when every run has one. Returns the strategy summary (also saved as strategy_summary.csv)."""
    first = next(iter(runs.values()))[0]
    long_run = (first.index[-1] - first.index[0]) > pd.Timedelta(days=14)

    # Operation
    if long_run:
        plot_operation_daily(runs, dt, cfg, outdir)
    else:
        plot_operation(runs, cfg, outdir, "timeseries_full_period", "Battery operation")
    week_end = first.index[0] + pd.Timedelta(days=7) - pd.Timedelta(minutes=1)
    plot_operation(runs, cfg, outdir, "timeseries_first_week", "Battery operation – first week",
                   first.index[0], week_end)
    for start in cfg.get("zoom_weeks", []):
        start = pd.Timestamp(start, tz=first.index.tz)
        plot_operation(runs, cfg, outdir, f"timeseries_week_{start:%Y-%m-%d}",
                       f"Battery operation – week from {start:%d %b %Y}",
                       start, start + pd.Timedelta(days=7) - pd.Timedelta(minutes=1))
    plot_daily_profile(runs, outdir)
    plot_soc_distribution(runs, cfg, outdir)

    # Economics
    plot_cumulative(runs, cfg, outdir)
    if (first.index[-1] - first.index[0]) > pd.Timedelta(days=31):
        plot_monthly(runs, dt, cfg, outdir)

    summary = None
    if has_trackers(runs):
        summary = strategy_summary(runs, dt, cfg)
        plot_economics(summary, runs, outdir)
        plot_soh(runs, cfg, outdir)
        plot_damage_by_type(runs, outdir)
        plot_cycles(runs, outdir)
        for strategy, (df, tracker) in runs.items():      # only runs with optimiser penalties
            plot_degradation_cost_check(df, tracker.history(), cfg, outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        summary.round(3).to_csv(outdir / "strategy_summary.csv", sep=";", decimal=",")
    print(f"Figures saved to {outdir}")
    return summary
# endregion
