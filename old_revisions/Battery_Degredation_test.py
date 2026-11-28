"""
Post-dispatch battery degradation assessment.

Model: Xu, Oudalov, Ulbig, Andersson & Kirschen (2018),
       "Modeling of Lithium-Ion Battery Degradation for Cell Life Assessment",
       IEEE Transactions on Smart Grid.

Reads the schedule written by Battery_optimization_rev2.py (battery_schedule.csv)
and calculates the "actual" degradation of that dispatch:

    1. Calendar ageing, integrated step by step:
           f_cal = sum_t  k_t * dt * S_sigma(soc_t) * S_T(T_t)
    2. Cycle ageing, using rainflow counting on the SoC profile:
           f_cyc = sum_i  n_i * S_delta(DoD_i) * S_sigma(mean SoC_i) * S_T(T_i)
       (n_i = 1 for full cycles, 0.5 for half cycles)
    3. Linearised degradation f_d = f_cal + f_cyc, then the nonlinear capacity loss
       with SEI formation:
           L = 1 - alpha_sei * exp(-beta_sei * f_d) - (1 - alpha_sei) * exp(-f_d)
           SOH = 1 - L

NOTE: the default parameters are the ones Xu et al. fitted to LMO cells.
For thesis results, refit S_delta, S_sigma, S_T and k_t to the chemistry you
are modelling (e.g. lab data for your cells).

Usage:
    python battery_degradation_xu.py                       # reads battery_schedule.csv
    python battery_degradation_xu.py path/to/schedule.csv

Requires: pip install rainflow
"""

import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rainflow

# --------------------------------------------------------------------------
# region Configuration
# --------------------------------------------------------------------------
CONFIG = {
    # Must match the optimisation script
    "capacity_mwh": 10.0,
    "soc_initial_frac": 0.50,       # SoC before the first step (not stored in the CSV)
    "timezone": "Europe/Oslo",

    # Cell temperature: constant value, used if the CSV has no "temp_c" column
    "temperature_c": 25.0,

    # End of life, as state of health (remaining capacity fraction)
    "eol_soh": 0.80,
}

# Xu et al. (2018), Table I (LMO cell)
XU_PARAMS = {
    # DoD stress: S_delta(d) = 1 / (k_delta1 * d**k_delta2 + k_delta3)
    "k_delta1": 1.40e5,
    "k_delta2": -5.01e-1,
    "k_delta3": -1.23e5,
    # SoC stress: S_sigma(s) = exp(k_sigma * (s - sigma_ref))
    "k_sigma": 1.04,
    "sigma_ref": 0.50,
    # Temperature stress: S_T(T) = exp(k_T * (T - T_ref) * T_ref / T), T in kelvin
    "k_T": 6.93e-2,
    "T_ref_c": 25.0,
    # Time stress: S_t(t) = k_t * t, t in seconds
    "k_t": 4.14e-10,
    # Nonlinear SEI-formation part
    "alpha_sei": 5.75e-2,
    "beta_sei": 121.0,
}
# endregion

# --------------------------------------------------------------------------
# region Stress functions
# --------------------------------------------------------------------------
def stress_dod(dod, p=XU_PARAMS):
    dod = np.asarray(dod, dtype=float)
    out = np.zeros_like(dod)
    pos = dod > 0
    out[pos] = 1.0 / (p["k_delta1"] * dod[pos] ** p["k_delta2"] + p["k_delta3"])
    return out


def stress_soc(soc, p=XU_PARAMS):
    return np.exp(p["k_sigma"] * (np.asarray(soc, dtype=float) - p["sigma_ref"]))


def stress_temp(temp_c, p=XU_PARAMS):
    T = np.asarray(temp_c, dtype=float) + 273.15
    T_ref = p["T_ref_c"] + 273.15
    return np.exp(p["k_T"] * (T - T_ref) * T_ref / T)


def capacity_loss(f_d, p=XU_PARAMS):
    f_d = np.asarray(f_d, dtype=float)
    a, b = p["alpha_sei"], p["beta_sei"]
    return 1 - a * np.exp(-b * f_d) - (1 - a) * np.exp(-f_d)
# endregion

# --------------------------------------------------------------------------
# region Data
# --------------------------------------------------------------------------
def load_schedule(path, cfg: dict) -> tuple[pd.DataFrame, float]:
    df = pd.read_csv(path, index_col=0)
    raw = df.index.astype(str)
    has_offset = raw.str.contains(r"[+-]\d{2}:\d{2}$|Z$", regex=True).any()
    if has_offset:
        # utc=True handles the change of UTC offset at daylight-saving transitions
        df.index = pd.to_datetime(raw, utc=True).tz_convert(cfg["timezone"])
    else:
        # No offset stored: timestamps are taken as they are (no shift)
        df.index = pd.to_datetime(raw)
    df = df.sort_index()
    dt_hours = df.index.to_series().diff().median() / pd.Timedelta(hours=1)
    if "temp_c" not in df.columns:
        df["temp_c"] = cfg["temperature_c"]
    return df, dt_hours
# endregion

# --------------------------------------------------------------------------
# region Degradation
# --------------------------------------------------------------------------
def assess_degradation(df: pd.DataFrame, dt_hours: float, cfg: dict,
                       p=XU_PARAMS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per-step time series, table of rainflow cycles)."""
    cap = cfg["capacity_mwh"]
    n = len(df)

    # SoC at step boundaries: initial value, then the end of each step
    soc_end = df["soc_mwh"].to_numpy() / cap
    soc_bound = np.concatenate([[cfg["soc_initial_frac"]], soc_end])
    temp = df["temp_c"].to_numpy(dtype=float)

    # 1) Calendar ageing, using the mean SoC within each step
    soc_step_mean = 0.5 * (soc_bound[:-1] + soc_bound[1:])
    dt_s = dt_hours * 3600
    f_cal = p["k_t"] * dt_s * stress_soc(soc_step_mean, p) * stress_temp(temp, p)

    # 2) Cycle ageing with rainflow counting
    # Boundary k is at the start of step k (boundary n = end of the last step)
    bound_time = df.index.append(pd.DatetimeIndex([df.index[-1] + pd.Timedelta(hours=dt_hours)]))
    rows = []
    for rng, mean, count, i_start, i_end in rainflow.extract_cycles(soc_bound):
        t_cycle = temp[i_start:max(i_end, i_start + 1)].mean()
        damage = count * stress_dod([rng], p)[0] * stress_soc(mean, p) * stress_temp(t_cycle, p)
        rows.append({
            "start": bound_time[i_start],
            "end": bound_time[i_end],
            "dod": rng, "mean_soc": mean, "count": count,
            "temp_c": t_cycle, "damage": damage, "end_step": i_end - 1,
        })
    cycles = pd.DataFrame(rows)

    # Cycle damage is booked at the step where the cycle closes
    f_cyc = np.zeros(n)
    if len(cycles):
        np.add.at(f_cyc, cycles["end_step"].to_numpy(), cycles["damage"].to_numpy())
        cycles = cycles.drop(columns="end_step")

    # 3) Linearised degradation and nonlinear capacity loss
    ts = pd.DataFrame(index=df.index)
    ts["soc_frac"] = soc_end
    ts["f_cal"] = f_cal
    ts["f_cyc"] = f_cyc
    ts["f_cal_cum"] = np.cumsum(f_cal)
    ts["f_cyc_cum"] = np.cumsum(f_cyc)
    ts["f_d"] = ts["f_cal_cum"] + ts["f_cyc_cum"]
    ts["soh"] = 1 - capacity_loss(ts["f_d"], p)
    return ts, cycles


def project_lifetime(f_d_period: float, period_years: float, cfg: dict,
                     p=XU_PARAMS) -> float:
    """Years until SOH reaches end of life, assuming the simulated period
    repeats with the same operation. Found by bisection (the loss is monotonic)."""
    target = 1 - cfg["eol_soh"]
    if f_d_period <= 0:
        return np.inf
    lo, hi = 0.0, 1.0
    while capacity_loss(hi * f_d_period, p) < target:
        hi *= 2
        if hi > 1e6:
            return np.inf
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if capacity_loss(mid * f_d_period, p) < target:
            lo = mid
        else:
            hi = mid
    return hi * period_years
# endregion

# --------------------------------------------------------------------------
# region Plots
# --------------------------------------------------------------------------
COLORS = {"soh": "#1baf7a", "cal": "#2a78d6", "cyc": "#eb6834",
          "eol": "#9a9994", "bar": "#6250d6"}

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 300, "font.size": 10,
    "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
    "legend.frameon": False,
})


def save_fig(fig, outdir: Path, name: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(outdir / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def date_axis(ax, index):
    loc = mdates.AutoDateLocator(tz=index.tz)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc, tz=index.tz))
    ax.set_xlim(index[0], index[-1])


def plot_soh_period(ts: pd.DataFrame, outdir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(ts.index, 100 * ts["soh"], color=COLORS["soh"], lw=1.6)
    ax1.set_ylabel("SOH [%]")
    ax1.set_title("State of health over the simulated period", loc="left", fontweight="bold")

    ax2.stackplot(ts.index, 100 * ts["f_cal_cum"], 100 * ts["f_cyc_cum"],
                  colors=[COLORS["cal"], COLORS["cyc"]], labels=["Calendar", "Cycle"])
    ax2.set_ylabel("Linearised degradation $f_d$ [%]")
    ax2.set_title("Contributions to linearised degradation", loc="left", fontweight="bold")
    ax2.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    date_axis(ax2, ts.index)
    fig.tight_layout()
    save_fig(fig, outdir, "degradation_soh_period")


def plot_cycle_distribution(cycles: pd.DataFrame, outdir: Path) -> None:
    if cycles.empty:
        return
    bins = np.linspace(0, 1, 21)
    centers = 100 * 0.5 * (bins[:-1] + bins[1:])
    which = np.clip(np.digitize(cycles["dod"], bins) - 1, 0, len(bins) - 2)
    count = np.bincount(which, weights=cycles["count"], minlength=len(bins) - 1)
    damage = np.bincount(which, weights=cycles["damage"], minlength=len(bins) - 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.bar(centers, count, width=4.2, color=COLORS["bar"])
    ax1.set_xlabel("Depth of discharge [%]")
    ax1.set_ylabel("Number of cycles")
    ax1.set_title("Rainflow cycles by depth", loc="left", fontweight="bold")
    ax2.bar(centers, 100 * damage / damage.sum(), width=4.2, color=COLORS["cyc"])
    ax2.set_xlabel("Depth of discharge [%]")
    ax2.set_ylabel("Share of cycle ageing [%]")
    ax2.set_title("Cycle ageing by depth", loc="left", fontweight="bold")
    for ax in (ax1, ax2):
        ax.grid(axis="x", visible=False)
        ax.set_xlim(0, 100)
    fig.tight_layout()
    save_fig(fig, outdir, "degradation_cycle_distribution")


def plot_lifetime(f_d_period: float, period_years: float, life_years: float,
                  cfg: dict, outdir: Path) -> None:
    horizon = min(1.2 * life_years, 50) if np.isfinite(life_years) else 30
    years = np.linspace(0, horizon, 400)
    soh = 1 - capacity_loss(years / period_years * f_d_period)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(years, 100 * soh, color=COLORS["soh"], lw=2)
    ax.axhline(100 * cfg["eol_soh"], color=COLORS["eol"], lw=0.8, ls="--")
    if np.isfinite(life_years) and life_years <= horizon:
        ax.axvline(life_years, color=COLORS["eol"], lw=0.8, ls="--")
        ax.annotate(f"EOL after {life_years:.1f} years",
                    xy=(life_years, 100 * cfg["eol_soh"]),
                    xytext=(5, 8), textcoords="offset points")
    ax.set_xlabel("Years of operation")
    ax.set_ylabel("SOH [%]")
    ax.set_xlim(0, horizon)
    ax.set_title("Projected SOH if the simulated period repeats",
                 loc="left", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, outdir, "degradation_lifetime_projection")
# endregion


def main() -> None:
    here = Path(__file__).parent
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "battery_schedule.csv"
    df, dt_hours = load_schedule(path, CONFIG)
    print(f"Loaded {len(df)} steps from {path.name}, time step = {dt_hours:g} h")

    ts, cycles = assess_degradation(df, dt_hours, CONFIG)

    period_years = len(df) * dt_hours / (365.25 * 24)
    f_d_period = ts["f_d"].iloc[-1]
    life_years = project_lifetime(f_d_period, period_years, CONFIG)
    efc = (cycles["count"] * cycles["dod"]).sum() if len(cycles) else 0.0

    print(f"\nSimulated period:        {period_years:.3f} years")
    print(f"Equivalent full cycles:    {efc:,.1f}")
    print(f"Calendar ageing f_cal:     {100 * ts['f_cal_cum'].iloc[-1]:.3f} %")
    print(f"Cycle ageing f_cyc:        {100 * ts['f_cyc_cum'].iloc[-1]:.3f} %")
    print(f"SOH at end of period:      {100 * ts['soh'].iloc[-1]:.2f} %")
    print(f"Projected life to {100 * CONFIG['eol_soh']:.0f} % SOH: {life_years:.1f} years")

    ts.to_csv(here / "degradation_timeseries.csv")
    cycles.to_csv(here / "degradation_cycles.csv", index=False)
    print("\nSaved degradation_timeseries.csv and degradation_cycles.csv")

    outdir = here / "figures"
    plot_soh_period(ts, outdir)
    plot_cycle_distribution(cycles, outdir)
    plot_lifetime(f_d_period, period_years, life_years, CONFIG, outdir)
    print(f"Figures saved to {outdir}")


if __name__ == "__main__":
    main()