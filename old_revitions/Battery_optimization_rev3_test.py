"""
Simple battery energy arbitrage optimisation with Pyomo.

Objective : maximise revenue from buying (charging) at low prices and
            selling (discharging) at high prices.
Constraints:
    - charge / discharge power limits
    - state-of-charge (SOC) limits, including charging and discharging efficiency

Optional degradation penalty (CONFIG["degradation"]["enabled"]), based on
Xu et al. (2018), "Modeling of Lithium-Ion Battery Degradation for Cell Life
Assessment", IEEE Trans. Smart Grid 9(2), 1131-1140, using the same stress
functions as Battery_Degredation_test.py:
    - Cycle ageing: the SOC range is split into depth segments (as in Xu et al.,
      "Factoring the cycle aging cost of batteries participating in electricity
      markets"). Energy discharged from segment j costs c_j, where c_j is the slope
      of the DoD stress curve Phi(DoD) over that segment, so a full cycle of
      depth d costs  cost_per_fd * Phi(d).
    - Calendar ageing: cost_per_fd * k_t * dt * S_sigma(SOC) * S_T(T), with the
      convex exponential S_sigma represented by tangent cuts (exact at the cut points).
    - cost_per_fd = battery replacement cost / f_d at end of life, i.e. the
      battery is "used up" when the linearised degradation f_d reaches the value
      that gives SOH = eol_soh in the nonlinear SEI model.

Units: power in MW, energy in MWh, price in currency/MWh (e.g. EUR/MWh).

Usage:
    python battery_arbitrage.py prices.csv
    python battery_arbitrage.py            # runs on a synthetic demo price series

The CSV needs a time column and a price column (names set in CONFIG below).

# rev 1: includes all inital data loading, optimization and plotting
# rev 2: includes option for day ahead knowledge or perfect knowledge, slight changes to model and added functions in region run
# rev 3: degradation cost penalty (cycle depth + calendar), switchable in CONFIG

future:

possobility of adding forecast, might not be that useful:
download, say, 10 years of price data, set the expected value of a specific day to the average of this day on prior years or 
even a moving average that sets the expected value for a day to the average of all previous years of this day +/- X days.
- Match weekday vs weekend, not just the date.
- Correct for the price level. forecast = historical profile * (mean of the last 14 days of actual prices / mean of the historical profile).
- Only use data from before the forecast date

degradation cost inside pyomo as a penalty:
- Throughput cost: a fixed cost per MWh discharged, e.g. battery replacement cost ÷ lifetime energy throughput. This is the easiest place to start.
- Cycle-depth cost: the SOC range is split into segments, each with its own marginal cost, so that deep cycles cost more than shallow ones.
  The standard reference is Xu et al. (2018), Factoring the cycle aging cost of batteries participating in electricity markets.
  This is a common way to bring depth of discharge into an LP or MILP.
- SOC-level cost: a cost for time spent at high SOC, which captures calendar ageing.
- C-rate cost: a cost that rises with power, using piecewise-linear segments of p_ch and p_dis.

Seperate function plotting the soh using similar degredation calculations as above:
- rainflow cycle-counting algorithm 
- plot identical to degredation penalty in order to see what pyomo "sees" 

move to different solver?
- Other solvers: Ipopt for smooth nonlinear problems (fast, but it only finds local optima and can't handle your binaries),
  or SCIP or Couenne for mixed-integer nonlinear problems (slower).

How to get high accuracy in practice

Optimisation: piecewise-linear cost for C-rate and SOC level, plus segment-based cycle-depth cost. This stays a MILP that Gurobi solves quickly.
Evaluation: a separate, fully nonlinear SOH model with rainflow counting, fitted to BattIQ's lab data. This model decides the actual lifetime.
Closing the gap: compare the degradation the optimiser predicted with what the SOH model calculates. If they drift apart, update the cost
coefficients from the SOH model and optimise again. This is iterative refinement, and it converges in a few rounds.
"""

import sys
from datetime import time

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyomo.environ as pyo
 
from pathlib import Path



# --------------------------------------------------------------------------
# region Configuration
# --------------------------------------------------------------------------
CONFIG = {
    # Battery
    "capacity_mwh": 10.0,               # usable energy capacity
    "p_charge_max_mw": 5.0,             # max charging power (grid side)
    "p_discharge_max_mw": 5.0,          # max discharging power (grid side)
    "eta_charge": 0.95,                 # charging efficiency (grid -> battery)
    "eta_discharge": 0.95,              # discharging efficiency (battery -> grid)
    "soc_min_frac": 0.05,                # min SOC as fraction of capacity
    "soc_max_frac": 1,                  # max SOC as fraction of capacity
    "soc_initial_frac": 0.50,           # starting SOC as fraction of capacity
    "self_discharge_pct_per_month": 2.0,  # share of stored energy lost per month (0 = off)
    "end_soc_equals_start": False,

    # Information available to the optimiser
    "foresight": "perfect",           # "day_ahead": prices for tomorrow are released at given time
                                        # "perfect": all prices known from the start, good benchmark
    "price_release_time": "13:00",      # local time when next-day prices become available


    # Data
    "timestep": 5,                     # timestep in minutes
    "solver": "gurobi_direct",          # or "glpk", "cbc", "gurobi", ...

    # plots
    "save_fig": False,
    "zoom_weeks": ["2025-07-07", "2025-11-03"],

    # Degradation cost penalty in the objective
    "degradation": {
        "enabled": True,                    # False = pure arbitrage (rev 2 behaviour)
        "cycle_cost": True,                 # depth-of-discharge (cycle) ageing
        "calendar_cost": True,              # SOC-dependent calendar ageing
        "battery_cost_eur_per_mwh": 60_000,  # replacement cost per MWh capacity (placeholder)
        "eol_soh": 0.80,                    # end of life (must match the assessment script)
        "temperature_c": 25.0,              # constant cell temperature
        "n_segments": 10,                   # number of depth segments for cycle cost
        "n_calendar_cuts": 8,               # tangent cuts for the SOC stress exponential
    },
}

# Xu et al. (2018), Table I (LMO cell). Must match Battery_Degredation_test.py
XU_PARAMS = {
    "k_delta1": 1.40e5, "k_delta2": -5.01e-1, "k_delta3": -1.23e5,   # DoD stress
    "k_sigma": 1.04, "sigma_ref": 0.50,                              # SOC stress
    "k_T": 6.93e-2, "T_ref_c": 25.0,                                 # temperature stress
    "k_t": 4.14e-10,                                                 # time stress [1/s]
    "alpha_sei": 5.75e-2, "beta_sei": 121.0,                         # SEI formation
}
# endregion

# --------------------------------------------------------------------------
# region Degradation cost
# --------------------------------------------------------------------------
def stress_dod(dod, p=XU_PARAMS):
    dod = np.atleast_1d(np.asarray(dod, dtype=float))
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
    a, b = p["alpha_sei"], p["beta_sei"]
    return 1 - a * np.exp(-b * f_d) - (1 - a) * np.exp(-f_d)


def f_d_at_eol(eol_soh: float, p=XU_PARAMS) -> float:
    """Linearised degradation f_d at which the nonlinear model gives SOH = eol_soh."""
    target, lo, hi = 1 - eol_soh, 0.0, 1.0
    while capacity_loss(hi, p) < target:
        hi *= 2
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if capacity_loss(mid, p) < target else (lo, mid)
    return hi


def convex_hull_lower(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Lower convex envelope of the points (x, y), evaluated at x. Needed because
    Xu's DoD stress curve is slightly concave at small depths, and the segment
    model only works (in an LP) if marginal costs increase with depth."""
    hull = [0]
    for i in range(1, len(x)):
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            # remove i2 if it lies above the line from i1 to i
            if (y[i2] - y[i1]) * (x[i] - x[i1]) >= (y[i] - y[i1]) * (x[i2] - x[i1]):
                hull.pop()
            else:
                break
        hull.append(i)
    return np.interp(x, x[hull], y[hull])


def degradation_coefficients(cfg: dict, dt: float, p=XU_PARAMS) -> dict:
    """Cost coefficients that the Pyomo model uses."""
    deg = cfg["degradation"]
    cap = cfg["capacity_mwh"]
    s_T = float(stress_temp(deg["temperature_c"], p))

    # EUR per unit of linearised degradation f_d
    replacement_cost = deg["battery_cost_eur_per_mwh"] * cap
    cost_per_fd = replacement_cost / f_d_at_eol(deg["eol_soh"], p)

    # Cycle cost: segment j covers depth j/J .. (j+1)/J (j = 0 is the top of the SOC range)
    J = deg["n_segments"]
    depth = np.linspace(0, 1, J + 1)
    phi = convex_hull_lower(depth, stress_dod(depth, p) * s_T)
    seg_cost = cost_per_fd * np.diff(phi) * J / cap     # EUR per MWh (battery side) discharged

    # Calendar cost per step: g(s) = cost_per_fd * k_t * dt_s * S_T * S_sigma(s), s = SOC fraction
    # Tangent cuts g(s_k) + g'(s_k) (s - s_k); g is convex, so max over cuts <= g (exact at s_k)
    s_k = np.linspace(cfg["soc_min_frac"], cfg["soc_max_frac"], deg["n_calendar_cuts"])
    g_k = cost_per_fd * p["k_t"] * dt * 3600 * s_T * stress_soc(s_k, p)
    cal_cuts = [(g, p["k_sigma"] * g, s) for g, s in zip(g_k, s_k)]   # (value, slope, point)

    return {"cost_per_fd": cost_per_fd, "seg_cost": seg_cost, "seg_size": cap / J,
            "n_segments": J, "cal_cuts": cal_cuts}


def initial_segments(soc0: float, cap: float, J: int) -> list[float]:
    """Spread the starting SOC over the depth segments, filling the deepest first
    (segment j spans SOC from (1 - (j+1)/J) * cap to (1 - j/J) * cap)."""
    size = cap / J
    return [min(max(soc0 - (1 - (j + 1) / J) * cap, 0.0), size) for j in range(J)]
# endregion

# --------------------------------------------------------------------------
# region Data
# --------------------------------------------------------------------------
def load_prices(path, cfg: dict) -> tuple[pd.Series, float]:
    data = pd.read_pickle(path)
    price = data["price"].sort_index().astype(float)

    step = pd.Timedelta(minutes=cfg["timestep"])
    data_step = price.index.to_series().diff().median()   # resolution of the raw data

    # Grid from first to last timestamp; extended so the last hour gets all its sub-steps
    end = price.index[-1] + max(data_step, step) - step
    grid = pd.date_range(price.index[0], end, freq=step)

    # For each grid point, take the last known price
    prices = price.reindex(grid, method="ffill")

    dt_hours = cfg["timestep"] / 60
    return prices, dt_hours
# endregion

# --------------------------------------------------------------------------
# region Model
# --------------------------------------------------------------------------
def self_discharge_retention(cfg: dict, dt: float) -> float:
    """Fraction of stored energy left after one step of length dt hours.
    A monthly loss r compounds to (1 - r) ** (dt / hours_per_month) per step."""
    r = cfg.get("self_discharge_pct_per_month", 0.0) / 100
    hours_per_month = 365.25 * 24 / 12
    return (1 - r) ** (dt / hours_per_month)


def build_model(prices: pd.Series, dt: float, cfg: dict,
                soc0: float, enforce_end_soc: bool) -> pyo.ConcreteModel:

    cap = cfg["capacity_mwh"]
    m = pyo.ConcreteModel()

    m.T = pyo.RangeSet(0, len(prices) - 1)
    m.price = pyo.Param(m.T, initialize=dict(enumerate(prices.values)))

    # Decision variables (grid-side power)
    m.p_ch = pyo.Var(m.T, bounds=(0, cfg["p_charge_max_mw"]))
    m.p_dis = pyo.Var(m.T, bounds=(0, cfg["p_discharge_max_mw"]))
    # SOC at the END of each step (MWh)
    m.soc = pyo.Var(m.T, bounds=(cfg["soc_min_frac"] * cap, cfg["soc_max_frac"] * cap))

    # SOC balance with efficiencies and self-discharge
    # (the stored energy at the start of a step is multiplied by the retention factor)
    retention = self_discharge_retention(cfg, dt)

    def soc_balance(m, t):
        prev = soc0 if t == m.T.first() else m.soc[t - 1]
        return m.soc[t] == retention * prev \
            + cfg["eta_charge"] * m.p_ch[t] * dt \
            - m.p_dis[t] * dt / cfg["eta_discharge"]
    m.soc_balance = pyo.Constraint(m.T, rule=soc_balance)

    if enforce_end_soc:
        m.end_soc = pyo.Constraint(expr=m.soc[m.T.last()] >= cfg["soc_initial_frac"] * cap)


    # No simultaneous charging and discharging
    # m.is_ch = pyo.Var(m.T, domain=pyo.Binary)
    # m.ch_lim = pyo.Constraint(
    #     m.T, rule=lambda m, t: m.p_ch[t] <= cfg["p_charge_max_mw"] * m.is_ch[t])
    # m.dis_lim = pyo.Constraint(
    #     m.T, rule=lambda m, t: m.p_dis[t] <= cfg["p_discharge_max_mw"] * (1 - m.is_ch[t]))

    # Degradation cost (EUR per step); terms that are switched off are zero
    if cfg.get("degradation", {}).get("enabled", False):
        add_degradation_cost(m, dt, cfg, soc0)
    for name in ("deg_cycle_cost", "deg_cal_cost"):
        if not hasattr(m, name):
            m.add_component(name, pyo.Expression(m.T, rule=lambda m, t: 0))

    # Objective: maximise arbitrage revenue minus degradation cost
    m.revenue = pyo.Expression(
        expr=sum(m.price[t] * (m.p_dis[t] - m.p_ch[t]) * dt for t in m.T))
    m.profit = pyo.Objective(
        expr=m.revenue - sum(m.deg_cycle_cost[t] + m.deg_cal_cost[t] for t in m.T),
        sense=pyo.maximize,
    )
    return m


def add_degradation_cost(m: pyo.ConcreteModel, dt: float, cfg: dict, soc0: float) -> None:
    deg = cfg["degradation"]
    cap = cfg["capacity_mwh"]
    eta_c, eta_d = cfg["eta_charge"], cfg["eta_discharge"]
    coef = degradation_coefficients(cfg, dt)
    retention = self_discharge_retention(cfg, dt)
    m.cost_per_fd = coef["cost_per_fd"]      # stored so results can be converted back to f_d

    if deg.get("cycle_cost", True):
        J = coef["n_segments"]
        m.J = pyo.RangeSet(0, J - 1)
        m.seg_cost = pyo.Param(m.J, initialize=dict(enumerate(coef["seg_cost"])))
        m.p_ch_seg = pyo.Var(m.T, m.J, bounds=(0, None))
        m.p_dis_seg = pyo.Var(m.T, m.J, bounds=(0, None))
        m.e_seg = pyo.Var(m.T, m.J, bounds=(0, coef["seg_size"]))
        e0 = initial_segments(soc0, cap, J)

        # Total power is the sum over segments. Together with the per-segment balance
        # below this makes soc[t] = sum_j e_seg[t, j] (the original SOC balance still holds).
        m.ch_split = pyo.Constraint(
            m.T, rule=lambda m, t: m.p_ch[t] == sum(m.p_ch_seg[t, j] for j in m.J))
        m.dis_split = pyo.Constraint(
            m.T, rule=lambda m, t: m.p_dis[t] == sum(m.p_dis_seg[t, j] for j in m.J))

        def seg_balance(m, t, j):
            prev = e0[j] if t == m.T.first() else m.e_seg[t - 1, j]
            return m.e_seg[t, j] == retention * prev + eta_c * m.p_ch_seg[t, j] * dt \
                - m.p_dis_seg[t, j] * dt / eta_d
        m.seg_balance = pyo.Constraint(m.T, m.J, rule=seg_balance)

        # Cost on energy leaving the cells; marginal cost rises with depth, so the
        # optimiser uses shallow segments first (no binaries needed for the ordering)
        m.deg_cycle_cost = pyo.Expression(m.T, rule=lambda m, t: sum(
            m.seg_cost[j] * m.p_dis_seg[t, j] * dt / eta_d for j in m.J))

    if deg.get("calendar_cost", True):
        cuts = coef["cal_cuts"]
        m.K = pyo.RangeSet(0, len(cuts) - 1)
        m.cal = pyo.Var(m.T, bounds=(0, None))

        # Mean SOC within the step (same as the assessment script)
        def soc_mean_frac(m, t):
            prev = soc0 if t == m.T.first() else m.soc[t - 1]
            return 0.5 * (prev + m.soc[t]) / cap

        m.cal_cut = pyo.Constraint(m.T, m.K, rule=lambda m, t, k: m.cal[t] >=
                                   cuts[k][0] + cuts[k][1] * (soc_mean_frac(m, t) - cuts[k][2]))
        m.deg_cal_cost = pyo.Expression(m.T, rule=lambda m, t: m.cal[t])
# endregion

# --------------------------------------------------------------------------
# region Run
# --------------------------------------------------------------------------
def solve(m: pyo.ConcreteModel, cfg: dict) -> None:
    solver = pyo.SolverFactory(cfg["solver"])
    # solver.options["TimeLimit"] = cfg.get("time_limit_s", 30)   # seconds per window
    # solver.options["MIPGap"] = cfg.get("mip_gap", 1e-4)         # 0.01 % is plenty
    # result = solver.solve(m) 
    result = solver.solve(m, tee=cfg.get("solver_log", True), load_solutions=True) 
    term = result.solver.termination_condition
    if term != pyo.TerminationCondition.optimal:
        raise RuntimeError(f"Solver did not find an optimal solution: {term}")


def results_frame(m: pyo.ConcreteModel, prices: pd.Series, dt: float) -> pd.DataFrame:
    df = pd.DataFrame({
        "price": prices.values,
        "charge_mw": [pyo.value(m.p_ch[t]) for t in m.T],
        "discharge_mw": [pyo.value(m.p_dis[t]) for t in m.T],
        "soc_mwh": [pyo.value(m.soc[t]) for t in m.T],
    }, index=prices.index)
    df["net_grid_mw"] = df["discharge_mw"] - df["charge_mw"]
    df["cashflow"] = df["price"] * df["net_grid_mw"] * dt
    # Degradation cost as the optimiser sees it (zero when disabled)
    df["deg_cycle_cost"] = [pyo.value(m.deg_cycle_cost[t]) for t in m.T]
    df["deg_cal_cost"] = [pyo.value(m.deg_cal_cost[t]) for t in m.T]
    df["net_cashflow"] = df["cashflow"] - df["deg_cycle_cost"] - df["deg_cal_cost"]
    return df.round(4)

def decision_times(prices: pd.Series, cfg: dict) -> list[pd.Timestamp]:
    """Times when the optimiser re-plans: the start of the data, then every
    price release (e.g. 13:00 each day) after that."""
    release = time.fromisoformat(cfg["price_release_time"])
    start, last = prices.index[0], prices.index[-1]
    days = pd.date_range(start.normalize(), last.normalize(), freq="D")
    releases = [d.replace(hour=release.hour, minute=release.minute) for d in days]
    return [start] + [r for r in releases if start < r <= last]
 
 
def prices_known_until(t: pd.Timestamp, cfg: dict) -> pd.Timestamp:
    """End (exclusive) of the prices known at time t. Before the daily release only
    today's prices are known; from the release on, tomorrow's are known as well.
    DateOffset keeps local midnight correct on daylight-saving days."""
    release = time.fromisoformat(cfg["price_release_time"])
    days_known = 2 if t.time() >= release else 1
    return t.normalize() + pd.DateOffset(days=days_known)
 
 
def run_perfect_foresight(prices: pd.Series, dt: float, cfg: dict) -> pd.DataFrame:
    """One optimisation over the whole dataset (all prices known in advance)."""
    soc0 = cfg["soc_initial_frac"] * cfg["capacity_mwh"]
    m = build_model(prices, dt, cfg, soc0, enforce_end_soc=cfg["end_soc_equals_start"])
    solve(m, cfg)
    return results_frame(m, prices, dt)
 
 
def run_day_ahead(prices: pd.Series, dt: float, cfg: dict) -> pd.DataFrame:
    """Rolling horizon. At each decision time the model is optimised over all prices
    published so far (from now until the end of tomorrow); only the decisions up to
    the next decision time are kept. The next optimisation starts from the SOC
    reached at that point. It is assumed that the first day's prices are known
    when the data starts."""
    times = decision_times(prices, cfg)
    soc0 = cfg["soc_initial_frac"] * cfg["capacity_mwh"]
    committed = []
 
    for k, t in enumerate(times):
        horizon_end = prices_known_until(t, cfg)
        window = prices[(prices.index >= t) & (prices.index < horizon_end)]
        is_last = k == len(times) - 1
        reaches_end = window.index[-1] == prices.index[-1]
 
        m = build_model(window, dt, cfg, soc0,
                        enforce_end_soc=cfg["end_soc_equals_start"] and reaches_end)
        solve(m, cfg)
        res = results_frame(m, window, dt)
 
        # Keep decisions until the next decision time (or everything in the last window)
        keep = res if is_last else res[res.index < times[k + 1]]
        committed.append(keep)
        soc0 = keep["soc_mwh"].iloc[-1]
 
        if True: # k % 30 == 0 or is_last:
            print(f"  [{k + 1}/{len(times)}] {t:%Y-%m-%d %H:%M}: "
                  f"optimised to {window.index[-1]:%Y-%m-%d %H:%M}")
 
    return pd.concat(committed)
# endregion

# --------------------------------------------------------------------------
# region Plots
# --------------------------------------------------------------------------
COLORS = {
    "price": "#52514e",         # neutral gray-ink
    "charge": "#2a78d6",        # blue
    "discharge": "#eb6834",     # orange
    "soc": "#1baf7a",           # aqua
    "profit": "#6250d6",        # violet (distinct from charge/discharge)
    "limit": "#9a9994",         # SOC / power limit lines
}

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
})


def save_fig(fig: plt.Figure, outdir: Path, name: str) -> None:
    """Save a figure as both PDF (vector, for LaTeX) and PNG."""
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(outdir / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def plot_timeseries(df: pd.DataFrame, cfg: dict, outdir: Path, name: str, title: str) -> None:
    """Three stacked panels on a shared time axis: price, charge/discharge power, SOC."""
    cap = cfg["capacity_mwh"]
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
    ax_pow.axhline(0, color="#0b0b0b", lw=0.8)
    for lim in (cfg["p_discharge_max_mw"], -cfg["p_charge_max_mw"]):
        ax_pow.axhline(lim, color=COLORS["limit"], lw=0.8, ls="--")
    ax_pow.set_ylabel("Power [MW]")
    ax_pow.set_title("Battery power (grid side)", loc="left")
    ax_pow.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2)

    # SOC (end of each step) in % of capacity
    soc_pct = 100 * df["soc_mwh"] / cap
    ax_soc.step(df.index, soc_pct, where="post", color=COLORS["soc"], lw=1.4)
    for lim in (cfg["soc_min_frac"], cfg["soc_max_frac"]):
        ax_soc.axhline(100 * lim, color=COLORS["limit"], lw=0.8, ls="--")
    ax_soc.set_ylim(-5, 105)
    ax_soc.set_ylabel("SOC [%]")
    ax_soc.set_title(f"State of charge (capacity {cap:g} MWh)", loc="left")

    locator = mdates.AutoDateLocator(tz=df.index.tz)
    ax_soc.xaxis.set_major_locator(locator)
    ax_soc.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=df.index.tz))
    ax_soc.set_xlim(df.index[0], df.index[-1])

    fig.tight_layout()
    save_fig(fig, outdir, name)


def plot_timeseries_daily(df: pd.DataFrame, dt: float, cfg: dict, outdir: Path,
                        name: str, title: str) -> None:
    """Long periods: the same three panels, aggregated per day so they stay readable.
    Price and SOC show the daily mean with a band from daily min to max;
    power is shown as energy charged/discharged per day."""
    cap = cfg["capacity_mwh"]
    daily = pd.DataFrame({
        "price_mean": df["price"].resample("D").mean(),
        "price_min": df["price"].resample("D").min(),
        "price_max": df["price"].resample("D").max(),
        "soc_mean": 100 * df["soc_mwh"].resample("D").mean() / cap,
        "soc_min": 100 * df["soc_mwh"].resample("D").min() / cap,
        "soc_max": 100 * df["soc_mwh"].resample("D").max() / cap,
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
    ax_e.axhline(0, color="#0b0b0b", lw=0.8)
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
    ax_soc.set_title(f"State of charge (capacity {cap:g} MWh)", loc="left")
    ax_soc.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2)

    locator = mdates.AutoDateLocator(tz=df.index.tz)
    ax_soc.xaxis.set_major_locator(locator)
    ax_soc.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=df.index.tz))
    ax_soc.set_xlim(df.index[0], df.index[-1])

    fig.tight_layout()
    save_fig(fig, outdir, name)


def plot_cumulative_profit(df: pd.DataFrame, outdir: Path) -> None:
    cum = df["cashflow"].cumsum()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(cum.index, cum, color=COLORS["profit"], lw=2)
    ax.axhline(0, color="#0b0b0b", lw=0.8)
    ax.set_title("Cumulative arbitrage profit", loc="left", fontweight="bold")
    ax.set_ylabel("Profit [EUR]")
    ax.annotate(f"{cum.iloc[-1]:,.0f} EUR", xy=(cum.index[-1], cum.iloc[-1]),
                xytext=(-5, 8), textcoords="offset points", ha="right")
    locator = mdates.AutoDateLocator(tz=df.index.tz)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=df.index.tz))
    ax.set_xlim(cum.index[0], cum.index[-1])
    fig.tight_layout()
    save_fig(fig, outdir, "cumulative_profit")


def plot_monthly(df: pd.DataFrame, dt: float, cfg: dict, outdir: Path) -> None:
    """Monthly profit, and monthly energy charged/discharged + full equivalent cycles."""
    monthly = pd.DataFrame({
        "profit": df["cashflow"],
        "charged_mwh": df["charge_mw"] * dt,
        "discharged_mwh": df["discharge_mw"] * dt,
    }).resample("MS").sum()
    labels = monthly.index.strftime("%b %Y")
    x = range(len(monthly))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    ax1.bar(x, monthly["profit"], color=COLORS["profit"], width=0.7)
    ax1.axhline(0, color="#0b0b0b", lw=0.8)
    ax1.set_ylabel("Profit [EUR]")
    ax1.set_title("Monthly arbitrage profit", loc="left", fontweight="bold")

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
    ax2.axhline(0, color="#0b0b0b", lw=0.8)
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
    soc_pct = 100 * df["soc_mwh"] / cfg["capacity_mwh"]
    weights = [100 / len(df)] * len(df)          # each step = its share of total time in %
    ax1.hist(soc_pct, bins=20, range=(0, 100), weights=weights, color=COLORS["soc"],
            edgecolor="white", linewidth=1)
    ax1.set_xlabel("SOC [%]")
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


def make_plots(df: pd.DataFrame, dt: float, cfg: dict, outdir: Path) -> None:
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
    print(f"Figures saved to {outdir}")
# endregion


def main() -> None:
    default_path = Path(__file__).parent / "spot_prices.pkl"
    path = sys.argv[1] if len(sys.argv) > 1 else default_path
    prices, dt = load_prices(path, CONFIG)
    print(f"Loaded {len(prices)} price points, time step = {dt:g} h"
          + ("" if path else " (synthetic demo data)"))


    if CONFIG["foresight"] == "perfect":
        print("Perfect foresight: optimising over the whole dataset at once")
        df = run_perfect_foresight(prices, dt, CONFIG)
    else:
        print(f"Day-ahead: prices for the next day released at {CONFIG['price_release_time']}")
        df = run_day_ahead(prices, dt, CONFIG)
    df = df.round(4)

    # print(df.to_string())
    print(f"\nArbitrage revenue:   {df['cashflow'].sum():,.2f}")
    print(f"Energy charged:      {df['charge_mw'].sum() * dt:,.2f} MWh")
    print(f"Energy discharged:   {df['discharge_mw'].sum() * dt:,.2f} MWh")
    deg = CONFIG["degradation"]
    if deg["enabled"]:
        cost_per_fd = degradation_coefficients(CONFIG, dt)["cost_per_fd"]
        cyc, cal = df["deg_cycle_cost"].sum(), df["deg_cal_cost"].sum()
        print(f"Degradation cost:    {cyc + cal:,.2f}  (cycle {cyc:,.2f}, calendar {cal:,.2f})")
        print(f"Net profit:          {df['net_cashflow'].sum():,.2f}")
        print(f"Predicted f_d:       cycle {100 * cyc / cost_per_fd:.3f} %, "
              f"calendar {100 * cal / cost_per_fd:.3f} %  (compare with the assessment script)")
    else:
        print("Degradation cost:    disabled")
 
    df.to_csv("battery_schedule.csv")
    print("Schedule saved to battery_schedule.csv")
 
    make_plots(df, dt, CONFIG, Path(__file__).parent / "figures")
 


    # m = build_model(prices, dt, CONFIG)
    # solve(m, CONFIG)
    # df = results_frame(m, prices, dt)

    # # print(df.to_string())
    # print(f"\nTotal profit:        {pyo.value(m.profit):,.2f}")
    # print(f"Energy charged:      {df['charge_mw'].sum() * dt:,.2f} MWh")
    # print(f"Energy discharged:   {df['discharge_mw'].sum() * dt:,.2f} MWh")

    # df.to_csv("battery_schedule.csv")
    # print("Schedule saved to battery_schedule.csv")

    # make_plots(df, dt, CONFIG, Path(__file__).parent / "Figures")

if __name__ == "__main__":
    main()