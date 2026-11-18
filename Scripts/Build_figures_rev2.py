"""
Figures for the battery optimisation.

make_plots(df, dt, cfg, outdir, tracker=None)
    Operation figures for one run. If the DegradationTracker is passed, the degradation
    figures are added: SOH over time, calendar/cycle damage split, the optimiser's predicted
    degradation cost against the tracker's, and the rainflow cycle distribution.

make_comparison_plots(runs, dt, cfg, outdir)
    Compares strategies, e.g. {"Degradation-ignorant": (df, tracker), "Degradation-aware": (df, tracker)}:
    SOH over time, SOH vs equivalent full cycles, and revenue / degradation cost / net value
    and projected lifetime. Also saves the numbers to strategy_summary.csv.

cfg is the original CONFIG (nominal capacity). SOC is shown in % of the capacity the optimiser
used at each step (column "capacity_mwh" when the SOH is tracked), so it stays correct as the
battery fades.
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import Battery_degradation_rev1 as degradation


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
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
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
                va="center", ha="left", fontsize=9, color=COLORS["ink"])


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
# region Operation plots (one run)
# --------------------------------------------------------------------------
def plot_timeseries(df: pd.DataFrame, cfg: dict, outdir: Path, name: str, title: str) -> None:
    """Three stacked panels on a shared time axis: price, charge/discharge power, SOC."""
    fig, (ax_p, ax_pow, ax_soc) = plt.subplots(
        3, 1, figsize=(10, 7.5), sharex=True, height_ratios=[1, 1, 1])
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")

    # Price
    ax_p.step(df.index, df["price"], where="post", color=COLORS["price"], lw=1.2)
    ax_p.set_ylabel("Price [EUR/MWh]")
    ax_p.set_title("Spot price", loc="left")

    # Charge (shown negative = power drawn from grid) and discharge (positive)
    ax_pow.fill_between(df.index, 0, df["discharge_mw"], step="post",
                        color=COLORS["discharge"], lw=0, label="Discharge (to grid)")
    ax_pow.fill_between(df.index, 0, -df["charge_mw"], step="post",
                        color=COLORS["charge"], lw=0, label="Charge (from grid)")
    ax_pow.axhline(0, color=COLORS["ink"], lw=0.8)
    for lim in (cfg["p_discharge_max_mw"], -cfg["p_charge_max_mw"]):
        ax_pow.axhline(lim, color=COLORS["limit"], lw=0.8, ls="--")
    ax_pow.set_ylabel("Power [MW]")
    ax_pow.set_title("Battery power (grid side)", loc="left")
    ax_pow.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2)

    # SOC (end of each step) in % of the capacity used at that step
    cap = capacity_series(df, cfg)
    ax_soc.step(df.index, soc_percent(df, cfg), where="post", color=COLORS["soc"], lw=1.4)
    for lim in (cfg["soc_min_frac"], cfg["soc_max_frac"]):
        ax_soc.axhline(100 * lim, color=COLORS["limit"], lw=0.8, ls="--")
    ax_soc.set_ylim(-5, 105)
    ax_soc.set_ylabel("SOC [%]")
    cap_txt = f"{cap.iloc[0]:.3g} MWh" if cap.nunique() == 1 else f"{cap.max():.3g}–{cap.min():.3g} MWh"
    ax_soc.set_title(f"State of charge (capacity {cap_txt})", loc="left")

    date_axis(ax_soc, df.index)
    fig.tight_layout()
    save_fig(fig, outdir, name)


def plot_timeseries_daily(df: pd.DataFrame, dt: float, cfg: dict, outdir: Path,
                          name: str, title: str) -> None:
    """Long periods: the same three panels, aggregated per day so they stay readable.
    Price and SOC show the daily mean with a band from daily min to max;
    power is shown as energy charged/discharged per day."""
    soc_pct = soc_percent(df, cfg)
    daily = pd.DataFrame({
        "price_mean": df["price"].resample("D").mean(),
        "price_min": df["price"].resample("D").min(),
        "price_max": df["price"].resample("D").max(),
        "soc_mean": soc_pct.resample("D").mean(),
        "soc_min": soc_pct.resample("D").min(),
        "soc_max": soc_pct.resample("D").max(),
        "charged": (df["charge_mw"] * dt).resample("D").sum(),
        "discharged": (df["discharge_mw"] * dt).resample("D").sum(),
    })
    x = daily.index

    fig, (ax_p, ax_e, ax_soc) = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")

    ax_p.fill_between(x, daily["price_min"], daily["price_max"],
                      color=COLORS["price"], alpha=0.2, lw=0, label="Daily min–max")
    ax_p.plot(x, daily["price_mean"], color=COLORS["price"], lw=1.4, label="Daily mean")
    ax_p.set_ylabel("Price [EUR/MWh]")
    ax_p.set_title("Spot price", loc="left")
    ax_p.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2)

    ax_e.bar(x, daily["discharged"], width=0.8, color=COLORS["discharge"],
             label="Discharged (to grid)")
    ax_e.bar(x, -daily["charged"], width=0.8, color=COLORS["charge"],
             label="Charged (from grid)")
    ax_e.axhline(0, color=COLORS["ink"], lw=0.8)
    ax_e.set_ylabel("Energy [MWh/day]")
    ax_e.set_title("Daily energy charged / discharged (grid side)", loc="left")
    ax_e.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2)

    ax_soc.fill_between(x, daily["soc_min"], daily["soc_max"],
                        color=COLORS["soc"], alpha=0.25, lw=0, label="Daily min–max")
    ax_soc.plot(x, daily["soc_mean"], color=COLORS["soc"], lw=1.4, label="Daily mean")
    for lim in (cfg["soc_min_frac"], cfg["soc_max_frac"]):
        ax_soc.axhline(100 * lim, color=COLORS["limit"], lw=0.8, ls="--")
    ax_soc.set_ylim(-5, 105)
    ax_soc.set_ylabel("SOC [%]")
    ax_soc.set_title("State of charge (% of current capacity)", loc="left")
    ax_soc.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2)

    date_axis(ax_soc, df.index)
    fig.tight_layout()
    save_fig(fig, outdir, name)


def plot_cumulative_profit(df: pd.DataFrame, outdir: Path) -> None:
    """Cumulative revenue. If the optimiser had a degradation penalty, also the cumulative
    degradation cost it expected and the net value (revenue - degradation cost)."""
    revenue = df["cashflow"].cumsum()
    cost_cols = [c for c in ("deg_cost_cycle", "deg_cost_cal") if c in df.columns]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(revenue.index, revenue, color=COLORS["profit"], label="Arbitrage revenue")
    end_label(ax, revenue.index[-1], revenue.iloc[-1], f"{revenue.iloc[-1]:,.0f} EUR")
    if cost_cols:
        cost = df[cost_cols].sum(axis=1).cumsum()
        net = revenue - cost
        ax.plot(cost.index, cost, color=COLORS["deg_cost"], label="Degradation cost (optimiser)")
        ax.plot(net.index, net, color=COLORS["net"], ls="--", lw=1.6, label="Net value")
        end_label(ax, cost.index[-1], cost.iloc[-1], f"{cost.iloc[-1]:,.0f} EUR")
        end_label(ax, net.index[-1], net.iloc[-1], f"{net.iloc[-1]:,.0f} EUR")
        ax.legend(loc="upper left")
        ax.set_title("Cumulative revenue, degradation cost and net value", loc="left", fontweight="bold")
    else:
        ax.set_title("Cumulative arbitrage revenue", loc="left", fontweight="bold")
    ax.axhline(0, color=COLORS["ink"], lw=0.8)
    ax.set_ylabel("EUR")
    date_axis(ax, revenue.index)
    fig.tight_layout()
    save_fig(fig, outdir, "cumulative_profit")


def plot_monthly(df: pd.DataFrame, dt: float, cfg: dict, outdir: Path) -> None:
    """Monthly revenue, and monthly energy charged/discharged."""
    monthly = pd.DataFrame({
        "profit": df["cashflow"],
        "charged_mwh": df["charge_mw"] * dt,
        "discharged_mwh": df["discharge_mw"] * dt,
    }).resample("MS").sum()
    labels = monthly.index.strftime("%b %Y")
    x = range(len(monthly))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    ax1.bar(x, monthly["profit"], color=COLORS["profit"], width=0.7)
    ax1.axhline(0, color=COLORS["ink"], lw=0.8)
    ax1.set_ylabel("Revenue [EUR]")
    ax1.set_title("Monthly arbitrage revenue", loc="left", fontweight="bold")

    w = 0.35
    ax2.bar([i - w / 2 for i in x], monthly["charged_mwh"], width=w,
            color=COLORS["charge"], label="Charged (from grid)")
    ax2.bar([i + w / 2 for i in x], monthly["discharged_mwh"], width=w,
            color=COLORS["discharge"], label="Discharged (to grid)")
    ax2.set_ylabel("Energy [MWh]")
    ax2.set_title("Monthly energy throughput", loc="left", fontweight="bold")
    ax2.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    ax2.set_xticks(list(x), labels, rotation=45, ha="right")
    for ax in (ax1, ax2):
        ax.grid(axis="x", visible=False)

    fig.tight_layout()
    save_fig(fig, outdir, "monthly_profit_and_energy")


def plot_daily_profile(df: pd.DataFrame, outdir: Path) -> None:
    """Average price and average charge/discharge power by time of day."""
    tod = df.index.hour + df.index.minute / 60
    prof = df.groupby(tod)[["price", "charge_mw", "discharge_mw"]].mean()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax1.step(prof.index, prof["price"], where="post", color=COLORS["price"], lw=1.6)
    ax1.set_ylabel("Price [EUR/MWh]")
    ax1.set_title("Average spot price by time of day", loc="left", fontweight="bold")

    ax2.fill_between(prof.index, 0, prof["discharge_mw"], step="post",
                     color=COLORS["discharge"], lw=0, label="Discharge (to grid)")
    ax2.fill_between(prof.index, 0, -prof["charge_mw"], step="post",
                     color=COLORS["charge"], lw=0, label="Charge (from grid)")
    ax2.axhline(0, color=COLORS["ink"], lw=0.8)
    ax2.set_ylabel("Avg. power [MW]")
    ax2.set_title("Average battery power by time of day", loc="left", fontweight="bold")
    ax2.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    ax2.set_xlabel("Hour of day")
    ax2.set_xticks(range(0, 25, 3))
    ax2.set_xlim(0, 24)

    fig.tight_layout()
    save_fig(fig, outdir, "average_daily_profile")


def plot_soc_and_price_distribution(df: pd.DataFrame, cfg: dict, outdir: Path) -> None:
    """Histograms of SOC and price (two separate panels, one axis each)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    weights = [100 / len(df)] * len(df)          # each step = its share of total time in %
    ax1.hist(soc_percent(df, cfg), bins=20, range=(0, 100), weights=weights, color=COLORS["soc"],
             edgecolor="white", linewidth=1)
    ax1.set_xlabel("SOC [% of current capacity]")
    ax1.set_ylabel("Share of time [%]")
    ax1.set_title("SOC distribution", loc="left", fontweight="bold")

    ax2.hist(df["price"], bins=40, weights=weights, color=COLORS["price"],
             edgecolor="white", linewidth=1)
    ax2.set_xlabel("Price [EUR/MWh]")
    ax2.set_ylabel("Share of time [%]")
    ax2.set_title("Price distribution", loc="left", fontweight="bold")
    for ax in (ax1, ax2):
        ax.grid(axis="x", visible=False)

    fig.tight_layout()
    save_fig(fig, outdir, "distributions")
# endregion


# --------------------------------------------------------------------------
# region Degradation plots (one run, needs the tracker)
# --------------------------------------------------------------------------
def plot_soh(log: pd.DataFrame, cfg: dict, outdir: Path) -> None:
    """SOH over time, and the linearised degradation split into calendar and cycle ageing."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)

    ax1.plot(log.index, 100 * log["soh"], color=COLORS["ink"])
    end_label(ax1, log.index[-1], 100 * log["soh"].iloc[-1], f"{100 * log['soh'].iloc[-1]:.2f} %")
    eol = 100 * cfg["degradation"]["eol_soh"]
    if 100 * log["soh"].min() < eol + 2:                        # only draw EOL if it is in view
        ax1.axhline(eol, color=COLORS["limit"], lw=0.8, ls="--")
    ax1.set_ylabel("SOH [%]")
    ax1.set_title("State of health (Xu et al. 2018, Eq. 12)", loc="left", fontweight="bold")

    ax2.stackplot(log.index, log["f_cal"], log["f_cyc"],
                  colors=[COLORS["calendar"], COLORS["cycle"]],
                  labels=["Calendar ageing", "Cycle ageing"], edgecolor="white", linewidth=1)
    share_cal = log["f_cal"].iloc[-1] / (log["f_cal"].iloc[-1] + log["f_cyc"].iloc[-1])
    end_label(ax2, log.index[-1], log["f_cal"].iloc[-1] / 2, f"Calendar {100 * share_cal:.0f} %")
    end_label(ax2, log.index[-1], log["f_cal"].iloc[-1] + log["f_cyc"].iloc[-1] / 2,
              f"Cycle {100 * (1 - share_cal):.0f} %")
    ax2.set_ylabel("Linearised degradation f_d [-]")
    ax2.set_title("Accumulated damage by type", loc="left", fontweight="bold")
    ax2.legend(loc="upper left")

    date_axis(ax2, log.index)
    fig.tight_layout()
    save_fig(fig, outdir, "soh_and_damage")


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
        ax.plot(log.index, opt, color=color, label="Optimiser (linear penalty)")
        ax.plot(log.index, trk, color=COLORS["ink"], ls="--", lw=1.6, label="Tracker (Xu model)")
        gap = 100 * (opt.iloc[-1] / trk.iloc[-1] - 1) if trk.iloc[-1] > 0 else np.nan
        end_label(ax, log.index[-1], trk.iloc[-1], f"{gap:+.1f} %")
        ax.set_ylabel("Cumulative cost [EUR]")
        ax.set_title(f"{title}: predicted vs assessed cost (label = optimiser vs tracker)",
                     loc="left", fontweight="bold")
        ax.legend(loc="upper left")
    date_axis(axes[-1, 0], log.index)
    fig.tight_layout()
    save_fig(fig, outdir, "degradation_cost_check")


def plot_cycles(cycles: pd.DataFrame, outdir: Path) -> None:
    """Rainflow cycles: how many cycles of each depth, and how much damage each depth causes."""
    if cycles.empty:
        return
    bins = np.linspace(0, 1, 21)
    which = np.clip(np.digitize(cycles["dod"], bins) - 1, 0, len(bins) - 2)
    by_bin = pd.DataFrame({
        "cycles": cycles["count"].groupby(which).sum(),
        "damage": cycles["damage"].groupby(which).sum(),
    }).reindex(range(len(bins) - 1), fill_value=0)
    centers = 100 * (bins[:-1] + bins[1:]) / 2
    width = 100 * (bins[1] - bins[0]) * 0.85

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.bar(centers, by_bin["cycles"], width=width, color=COLORS["cycle"])
    ax1.set_xlabel("Depth of discharge [%]")
    ax1.set_ylabel("Number of cycles")
    ax1.set_title("Rainflow cycles by depth", loc="left", fontweight="bold")

    share = 100 * by_bin["damage"] / by_bin["damage"].sum()
    ax2.bar(centers, share, width=width, color=COLORS["cycle"])
    ax2.set_xlabel("Depth of discharge [%]")
    ax2.set_ylabel("Share of cycle damage [%]")
    ax2.set_title("Cycle damage by depth", loc="left", fontweight="bold")
    for ax in (ax1, ax2):
        ax.set_xlim(0, 100)
        ax.grid(axis="x", visible=False)

    fig.tight_layout()
    save_fig(fig, outdir, "rainflow_cycles")
# endregion


# --------------------------------------------------------------------------
# region Strategy comparison (several runs)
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
        })
    return pd.DataFrame(rows).set_index("strategy")


def make_comparison_plots(runs: dict, dt: float, cfg: dict, outdir: Path) -> pd.DataFrame:
    """runs: {"name": (df, tracker), ...}, in a fixed order (it decides the colours)."""
    colors = dict(zip(runs, STRATEGY_COLORS))

    # SOH over time and SOH vs equivalent full cycles
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for name, (df, tracker) in runs.items():
        log = soh_log(tracker, df.index[0])
        ax1.plot(log.index, 100 * log["soh"], color=colors[name], label=name)
        ax2.plot(log["efc"], 100 * log["soh"], color=colors[name], label=name)
        end_label(ax1, log.index[-1], 100 * log["soh"].iloc[-1], f"{100 * log['soh'].iloc[-1]:.2f} %")
    ax1.set_ylabel("SOH [%]")
    ax1.set_title("State of health over time", loc="left", fontweight="bold")
    date_axis(ax1, log.index)
    ax1.legend(loc="lower left")
    ax2.set_xlabel("Equivalent full cycles")
    ax2.set_ylabel("SOH [%]")
    ax2.set_title("SOH vs equivalent full cycles", loc="left", fontweight="bold")
    ax2.legend(loc="lower left")
    fig.tight_layout()
    save_fig(fig, outdir, "comparison_soh")

    # Economics and lifetime: one panel per unit
    summary = strategy_summary(runs, dt, cfg)
    names = list(summary.index)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[2, 1])
    metrics = [("revenue_eur", "Revenue"), ("degradation_cost_eur", "Degradation cost"),
               ("net_value_eur", "Net value")]
    w = 0.8 / len(names)
    for i, name in enumerate(names):
        x = np.arange(len(metrics)) + (i - (len(names) - 1) / 2) * w
        vals = [summary.loc[name, m] for m, _ in metrics]
        bars = ax1.bar(x, vals, width=w * 0.95, color=colors[name], label=name)
        ax1.bar_label(bars, labels=[f"{v:,.0f}" for v in vals], fontsize=8, padding=2)
    ax1.set_xticks(range(len(metrics)), [lbl for _, lbl in metrics])
    ax1.axhline(0, color=COLORS["ink"], lw=0.8)
    ax1.set_ylabel("EUR over the simulated period")
    ax1.set_title("Revenue, degradation cost and net value", loc="left", fontweight="bold")
    ax1.legend(loc="upper right")

    life = summary["projected_life_years"]
    bars = ax2.bar(range(len(names)), life, width=0.6, color=[colors[n] for n in names])
    ax2.bar_label(bars, labels=[f"{v:.1f} y" for v in life], fontsize=9, padding=2)
    ax2.set_xticks(range(len(names)), names, rotation=15, ha="right")
    ax2.set_ylabel("Years to end of life")
    ax2.set_title("Projected lifetime", loc="left", fontweight="bold")
    for ax in (ax1, ax2):
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save_fig(fig, outdir, "comparison_economics")

    outdir.mkdir(parents=True, exist_ok=True)
    summary.round(3).to_csv(outdir / "strategy_summary.csv")
    print(f"Comparison figures and strategy_summary.csv saved to {outdir}")
    return summary
# endregion


# --------------------------------------------------------------------------
# region Make all
# --------------------------------------------------------------------------
def make_plots(df: pd.DataFrame, dt: float, cfg: dict, outdir: Path, tracker=None) -> None:
    # Whole period: full resolution if short, daily aggregates if long
    title = f"Battery operation {df.index[0]:%d %b %Y} – {df.index[-1]:%d %b %Y}"
    if (df.index[-1] - df.index[0]) > pd.Timedelta(days=14):
        plot_timeseries_daily(df, dt, cfg, outdir, "timeseries_full_period", title)
    else:
        plot_timeseries(df, cfg, outdir, "timeseries_full_period", title)

    # Zoomed periods at full resolution, where individual cycles are visible
    week = df.loc[: df.index[0] + pd.Timedelta(days=7) - pd.Timedelta(minutes=1)]
    plot_timeseries(week, cfg, outdir, "timeseries_first_week",
                    "Battery operation – first week")
    for start in cfg.get("zoom_weeks", []):
        start = pd.Timestamp(start, tz=df.index.tz)
        sub = df.loc[start: start + pd.Timedelta(days=7) - pd.Timedelta(minutes=1)]
        if len(sub):
            plot_timeseries(sub, cfg, outdir, f"timeseries_week_{start:%Y-%m-%d}",
                            f"Battery operation – week from {start:%d %b %Y}")

    plot_cumulative_profit(df, outdir)
    if (df.index[-1] - df.index[0]) > pd.Timedelta(days=31):
        plot_monthly(df, dt, cfg, outdir)
    plot_daily_profile(df, outdir)
    plot_soc_and_price_distribution(df, cfg, outdir)

    if tracker is not None:
        plot_soh(soh_log(tracker, df.index[0]), cfg, outdir)
        plot_degradation_cost_check(df, tracker.history(), cfg, outdir)
        plot_cycles(tracker.cycles, outdir)
    print(f"Figures saved to {outdir}")
# endregion