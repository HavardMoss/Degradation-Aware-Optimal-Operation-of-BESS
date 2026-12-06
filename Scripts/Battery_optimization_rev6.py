"""
# rev 1: includes all inital data loading, optimization and plotting
# rev 2: includes option for day ahead knowledge or perfect knowledge, slight changes to model and added functions in region run
# rev 3: self discharge and overhaul to structure
# rev 4: degredation tracker on SoH added
# rev 5: degredation penalty to optimization objective
# rev 6: Paralellization of degredation-aware and -ignorant models. Builds model once instead of rebuilding each rolling horizon.

notes:

add "run until end of life". repeats period until end of life
add perfect foresight to day ahead_prices in order to implement functions like capacity fade, etc for better comparison
add forecast (little to no difference)
add C-rate cost to degredation model and optimization penalty
"""

# libraries
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pyomo.environ as pyo
from pyomo.contrib import appsi
import copy

# Scripts
import config as cfg
import Battery_degradation_rev2 as degradation
import Build_figures_rev3 as fig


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
def build_model(N: int, dt: float, cfg: dict) -> pyo.ConcreteModel:
    """Built ONCE per run with N steps (the longest window). Everything that changes between
    days is a mutable Param and is loaded with set_window() before each solve.

    The model is written per unit of capacity, this way we only have to update a few numbers each day.
    model includes self discharge and degradation penalties. """

    m = pyo.ConcreteModel()

    m.T = pyo.RangeSet(0, N - 1)
    m.price = pyo.Param(m.T, mutable=True, initialize=0.0)
    m.is_active = pyo.Param(m.T, mutable=True, initialize=1.0)   # 0 = padding after a short window
    m.cap = pyo.Param(mutable=True, initialize=cfg["capacity_mwh"])  # current (faded) capacity
    m.soc0 = pyo.Param(mutable=True, initialize=cfg["soc_initial_frac"])
    m.end_req = pyo.Param(mutable=True, initialize=0.0)          # min. SOC at the end (0 = none)

    # Decision variables (per unit of capacity), no power in the padding
    m.p_ch = pyo.Var(m.T, bounds=lambda m, t: (0, cfg["p_charge_max_mw"] / m.cap * m.is_active[t]))
    m.p_dis = pyo.Var(m.T, bounds=lambda m, t: (0, cfg["p_discharge_max_mw"] / m.cap * m.is_active[t]))
    m.soc = pyo.Var(m.T, bounds=(cfg["soc_min_frac"], cfg["soc_max_frac"]))

    m.self_dis = pyo.Expression(m.T, rule=lambda m, t: self_discharge(
        m.soc0 if t == m.T.first() else m.soc[t - 1], cfg, dt))

    # SOC balance with efficiencies and self discharge
    def soc_balance(m, t):
        prev = m.soc0 if t == m.T.first() else m.soc[t - 1]
        return m.soc[t] == prev - m.self_dis[t]\
            + m.p_ch[t]  * dt * cfg["eta_charge"] \
            - m.p_dis[t] * dt / cfg["eta_discharge"]
    m.soc_balance = pyo.Constraint(m.T, rule=soc_balance)

    # end SoC must be more or equal to end_req (set to the initial SoC in set_window when required)
    m.end_soc = pyo.Constraint(expr=m.soc[m.T.last()] >= m.end_req)

    # Whether simultaneous charging and discharging is allowed
    if not cfg["sim_ch_dis"]:
        m.is_ch = pyo.Var(m.T, domain=pyo.Binary)
        m.ch_lim = pyo.Constraint(
            m.T, rule=lambda m, t: m.p_ch[t] <= cfg["p_charge_max_mw"] / m.cap * m.is_ch[t])
        m.dis_lim = pyo.Constraint(
            m.T, rule=lambda m, t: m.p_dis[t] <= cfg["p_discharge_max_mw"] / m.cap * (1 - m.is_ch[t]))

    revenue = sum(m.price[t] * m.cap * (m.p_dis[t] - m.p_ch[t]) * dt for t in m.T)


    deg = cfg["degradation"]
    deg_cycle, deg_cal = 0, 0
    if deg["enabled"]:
        c = degradation_coefficients(cfg, dt)

        # The degredaation is split into J equal segments
        # each segment costs seg_cost[J] EUR per unit of capacity (found in degradation_coefficients() function)
        # Deep cycles cost more per MWh
        if deg["cycle_cost"]:
            J = len(c["seg_cost"])                                    # J segments
            m.J = pyo.RangeSet(0, J - 1)
            m.e_seg = pyo.Var(m.T, m.J, bounds=(0, 1 / J))            # fraction of capacity in each segment at the end of period t
            m.e_seg0 = pyo.Var(m.J, bounds=(0, 1 / J))                # --- || --- at the start of the horizon
            m.p_ch_seg = pyo.Var(m.T, m.J, domain=pyo.NonNegativeReals)
            m.p_dis_seg = pyo.Var(m.T, m.J, domain=pyo.NonNegativeReals)

            # the sum of all segments must equal its "counterpart"
            m.seg_start = pyo.Constraint(expr=sum(m.e_seg0[j] for j in m.J) == m.soc0)
            m.seg_sum = pyo.Constraint(m.T, rule=lambda m, t: sum(m.e_seg[t, j] for j in m.J) == m.soc[t])
            m.seg_ch = pyo.Constraint(m.T, rule=lambda m, t: sum(m.p_ch_seg[t, j] for j in m.J) == m.p_ch[t])
            m.seg_dis = pyo.Constraint(m.T, rule=lambda m, t: sum(m.p_dis_seg[t, j] for j in m.J) == m.p_dis[t])

            # "<=" lets the self-discharge loss come out of any segment,
            # the total is still fixed exactly by seg_sum and soc_balance.
            def seg_balance(m, t, j):
                prev = m.e_seg0[j] if t == m.T.first() else m.e_seg[t - 1, j]
                return m.e_seg[t, j] <= prev \
                    + m.p_ch_seg[t, j] * dt * cfg["eta_charge"] \
                    - m.p_dis_seg[t, j] * dt / cfg["eta_discharge"]
            m.seg_balance = pyo.Constraint(m.T, m.J, rule=seg_balance)

            # cost of cycling power. "seg_cost" is a full cycle,
            # charged on the discharge side only, so charging is not penalised separately
            deg_cycle = (sum(
                c["seg_cost"][j] * m.p_dis_seg[t, j] * dt / cfg["eta_discharge"]
                for t in m.T for j in m.J))
            m._deg_seg_cost, m._eta_dis = c["seg_cost"], cfg["eta_discharge"]   # for results_frame

        # Calendar ageing: cost per step = cost_per_fd * k_t * dt * S_sigma(mean SOC) * S_T.
        # S_sigma is convex, so z_t >= every tangent gives an LP that matches it at the cut points.
        if deg["calendar_cost"]:
            m.z_cal = pyo.Var(m.T, domain=pyo.NonNegativeReals)       # EUR per step
            m.K = pyo.RangeSet(0, len(c["cal_soc"]) - 1)

            def cal_cut(m, t, k):
                prev = m.soc0 if t == m.T.first() else m.soc[t - 1]
                soc_mean = 0.5 * (prev + m.soc[t])
                return m.z_cal[t] >= c["cal_value"][k] + c["cal_slope"][k] * (soc_mean - c["cal_soc"][k])
            m.cal_cut = pyo.Constraint(m.T, m.K, rule=cal_cut)

            deg_cal = sum(m.is_active[t] * m.z_cal[t] for t in m.T)  # no calendar cost in the padding

    # Objective: maximise arbitrage revenue minus degradation cost
    m.deg_cycle = pyo.Expression(expr=deg_cycle)
    m.deg_cal = pyo.Expression(expr=deg_cal)
    m.profit = pyo.Objective(expr=revenue - m.deg_cycle - m.deg_cal, sense=pyo.maximize)
    return m

def degradation_coefficients(cfg: dict, dt: float) -> dict:
    """Penalty coefficients for build_model, computed with the same Xu functions the tracker uses.

    cost_per_fd: EUR per unit of linearised degradation f_d = replacement cost / f_d at end of life
                 (constant lifetime-average price).
    seg_cost:    EUR per unit of capacity taken from depth segment j (= EUR/MWh * capacity). Discharging
                 the whole capacity costs cost_per_fd * S_T * S_delta(1), i.e. one full cycle of damage. Note: Xu's LMO fit of
                 S_delta is concave near zero depth, so segment 0 costs more than segment 1. The LP
                 always uses the cheapest segments first, so shallow cycles are slightly underpriced.
                 S_sigma is left out (= 1) because a cycle's mean SOC is unknown inside the LP.
    cal_*:       tangent points, values and slopes of the calendar cost per step vs SOC fraction.
    Nothing here depends on the current (faded) capacity, so it is computed once per run.
    """
    deg = cfg["degradation"]
    p = degradation.params
    nominal = cfg.get("nominal_capacity_mwh", cfg["capacity_mwh"])   # replacement cost is for the nominal size
    temp = deg.get("temperature_c", 25.0)

    f_eol = degradation.f_d_from_soh(deg["eol_soh"], p)
    cost_per_fd = deg["battery_cost_eur_per_mwh"] * nominal / f_eol     # 100% value at 100% SOH, 0% value at 80% SOH
    s_temp = float(degradation.stress_temp(temp, p))

    # Cycle depth segments
    J = deg["n_segments"]
    phi = degradation.stress_dod(np.linspace(0, 1, J + 1), p)   # damage of a full cycle of depth j/J
    seg_cost = cost_per_fd * s_temp * np.diff(phi) * J          # EUR per unit of capacity (np.diff = phi[j+1] - phi[j])

    # Calendar tangent cuts over the allowed SOC range
    soc_pts = np.linspace(cfg["soc_min_frac"], cfg["soc_max_frac"], deg["n_calendar_cuts"])
    cal_value = cost_per_fd * degradation.calendar_ageing(soc_pts, soc_pts, temp, dt, p)
    cal_slope = p["k_sigma"] * cal_value        # derivative of calendar cost (cal_value) gives us the slope

    return {"cost_per_fd": cost_per_fd, "seg_cost": seg_cost,
            "cal_soc": soc_pts, "cal_value": cal_value, "cal_slope": cal_slope}

def self_discharge(soc_prev, cfg: dict, dt: float):
    """Self-discharge as a fraction of capacity during one step, linear in the SOC at the start of the step:"""
    r_h = cfg["self_discharge_pct_per_month"] / 100 / (365.25 * 24 / 12)
    k = cfg["self_discharge_soc_slope"]
    ref = cfg["self_discharge_soc_ref"]
    return r_h * dt * (1 + k * (soc_prev - ref))

def set_window(m: pyo.ConcreteModel, prices: pd.Series, soc0: float, cap: float, end_req: float) -> None:
    """Load one window into the model. soc0 and end_req in MWh, cap = current capacity in MWh.
    Steps after the end of a short window are padding: zero price, no power, no calendar cost."""
    n = len(prices)
    values = prices.to_numpy(dtype=float)
    for t in m.T:
        m.price[t] = values[t] if t < n else 0.0
        m.is_active[t] = 1.0 if t < n else 0.0
    m.cap = cap
    m.soc0 = soc0 / cap
    m.end_req = end_req / cap
# endregion

# --------------------------------------------------------------------------
# region Run
# --------------------------------------------------------------------------
def solve(m: pyo.ConcreteModel, cfg: dict) -> None:
    # The persistent solver is created once per model and keeps it in memory. Only the mutable
    # params change between solves, so the checks for other changes are switched off.
    if not hasattr(m, "_solver"):
        if cfg["solver"].startswith("gurobi"):
            m._solver = appsi.solvers.Gurobi()
            m._solver.gurobi_options["Threads"] = cfg["solver_threads"]
        else:
            m._solver = appsi.solvers.Highs()
        m._solver.config.stream_solver = cfg["solver_log"]   # print solver output
        uc = m._solver.update_config
        uc.check_for_new_or_removed_constraints = False
        uc.check_for_new_or_removed_vars = False
        uc.check_for_new_or_removed_params = False
        uc.check_for_new_objective = False
        uc.update_constraints = False
        uc.update_vars = False
        uc.update_named_expressions = False
        uc.update_objective = False
        uc.update_params = True             # the only thing that changes
    result = m._solver.solve(m)
    term = result.termination_condition
    if term != appsi.base.TerminationCondition.optimal:
        raise RuntimeError(f"Solver did not find an optimal solution: {term}")
    result.solution_loader.load_vars()

def results_frame(m: pyo.ConcreteModel, prices: pd.Series, dt: float) -> pd.DataFrame:
    T = range(len(prices))                  # only the real steps, not the padding
    cap = pyo.value(m.cap)                  # per unit of capacity -> MW and MWh
    df = pd.DataFrame({
        "price": prices.values,
        "charge_mw": [m.p_ch[t].value * cap for t in T],
        "discharge_mw": [m.p_dis[t].value * cap for t in T],
        "soc_mwh": [m.soc[t].value * cap for t in T],
    }, index=prices.index)
    df["net_grid_mw"] = df["discharge_mw"] - df["charge_mw"]
    df["cashflow"] = df["price"] * df["net_grid_mw"] * dt

    # Degradation cost as the optimiser saw it, to compare with the tracker afterwards
    if hasattr(m, "p_dis_seg"):
        c = m._deg_seg_cost
        df["deg_cost_cycle"] = [sum(c[j] * m.p_dis_seg[t, j].value for j in m.J) * dt / m._eta_dis
                                for t in T]
    if hasattr(m, "z_cal"):
        df["deg_cost_cal"] = [m.z_cal[t].value for t in T]
    return df.round(4)

# does not work for initial soh != 1
def run_perfect_foresight(prices: pd.Series, dt: float, cfg: dict) -> pd.DataFrame:
    """One optimisation over the whole dataset (all prices known in advance)."""
    soc0 = cfg["soc_initial_frac"] * cfg["capacity_mwh"]
    m = build_model(len(prices), dt, cfg)
    set_window(m, prices, soc0, cfg["capacity_mwh"], end_req=soc0 if cfg["end_soc_equals_start"] else 0.0)
    solve(m, cfg)
    return results_frame(m, prices, dt)

def run_day_ahead(prices: pd.Series, dt: float, cfg: dict, verbose=True) -> pd.DataFrame:
    """Rolling horizon. At each decision time the model is optimised over all prices
    published so far (from now until the end of tomorrow), only the decisions up to
    the next decision time are kept. The next optimisation starts from the SOC
    reached at that point. It is assumed that the first day's prices are known
    when the data starts. The model is built once and only updated each day."""
    times = [t for t in prices.index if t.hour == int(cfg["price_release_time"]) and t.minute == 0]
    windows = [prices[(prices.index >= t) & (prices.index < t.normalize() + pd.DateOffset(days=2))]
               for t in times]

    # Work on a copy so the capacity updates do not change the original CONFIG
    run_cfg = dict(cfg)
    nominal_cap = cfg["capacity_mwh"]
    run_cfg["nominal_capacity_mwh"] = nominal_cap
    deg = cfg["degradation"]
    tracker = degradation.DegradationTracker(cfg) if deg["track_soh"] else None
    if tracker:
        run_cfg["capacity_mwh"] = nominal_cap * tracker.soh   # soh_initial may be below 1

    soc0 = cfg["soc_initial_frac"] * run_cfg["capacity_mwh"]
    committed = []
    m = build_model(max(len(w) for w in windows), dt, run_cfg)    # length of the longest window (DST days)

    for k, t in enumerate(times):
        window = windows[k]
        is_last = k == len(times) - 1
        reaches_end = window.index[-1] == prices.index[-1]
        end_req = cfg["soc_initial_frac"] * run_cfg["capacity_mwh"] if cfg["end_soc_equals_start"] and reaches_end else 0.0

        set_window(m, window, soc0, run_cfg["capacity_mwh"], end_req)
        solve(m, cfg)
        res = results_frame(m, window, dt)

        # Keep decisions until the next decision time (or everything in the last window)
        keep = (res if is_last else res[res.index < times[k + 1]]).copy()
        keep["capacity_mwh"] = run_cfg["capacity_mwh"]
        committed.append(keep)
        soc0 = keep["soc_mwh"].iloc[-1]

        if tracker:
            soh = tracker.update(keep, run_cfg["capacity_mwh"], dt)
            run_cfg["capacity_mwh"] = nominal_cap * soh
            # The stored energy is kept, but it cannot exceed the new maximum
            soc0 = min(soc0, run_cfg["soc_max_frac"] * run_cfg["capacity_mwh"])


        if verbose:
            print(f"  [{k + 1}/{len(times)}] {t:%Y-%m-%d %H:%M}: "
                  f"optimised to {window.index[-1]:%Y-%m-%d %H:%M}")

        # # Optionally stop when the battery reaches end of life
        # if tracker and deg.get("stop_at_eol", False) and tracker.soh <= deg["eol_soh"]:
        #     print(f"End of life (SOH {100 * tracker.soh:.1f} %) reached at {keep.index[-1]}")
        #     break

    return pd.concat(committed), tracker
# endregion

# --------------------------------------------------------------------------
# region Main
# --------------------------------------------------------------------------
def main() -> None:
    path = Path(__file__).parent.parent / "Data"
    CONFIG = cfg.CONFIG
    prices, dt = load_prices(path / "spot_prices.pkl", CONFIG)
    print(f"Loaded {len(prices)} price points, time step = {dt:g} h")

    other = None
    if CONFIG["Perfect_Foresight"]:
        print("Perfect foresight: optimising over the whole dataset at once")
        df = run_perfect_foresight(prices, dt, CONFIG)
        tracker = None
        if CONFIG["degradation"]["track_soh"]:
            # One solve, so no capacity feedback: assess the whole schedule afterwards
            tracker = degradation.DegradationTracker(CONFIG)
            tracker.update(df, CONFIG["capacity_mwh"], dt)
    else:
        print(f"Day-ahead: prices for the next day released at {CONFIG['price_release_time']}")
        compare = CONFIG["save_fig"]

        if compare:
            # Run both strategies at the same time in parallell
            other_cfg = copy.deepcopy(CONFIG)     # deepcopy: "degradation" is a nested dict
            other_cfg["degradation"]["enabled"] = not CONFIG["degradation"]["enabled"]
            print("Running degradation-aware and -ignorant strategies in parallel ...")
            with ProcessPoolExecutor(max_workers=2) as ex:
                f_this = ex.submit(run_day_ahead, prices, dt, CONFIG, False)
                f_other = ex.submit(run_day_ahead, prices, dt, other_cfg, False)
                df, tracker = f_this.result()     # waits until this run is done
                other = f_other.result()
        else:
            df, tracker = run_day_ahead(prices, dt, CONFIG)
    df = df.round(4)

    # print(df.to_string())
    print(f"\nRevenue:                          {df['cashflow'].sum():,.2f}")
    if tracker:
        deg_cols = [c for c in ("deg_cost_cycle", "deg_cost_cal") if c in df.columns]
        cost_per_fd = degradation_coefficients(CONFIG, dt)["cost_per_fd"]
        deg_cost = (tracker.f_cal + tracker.f_cyc) * cost_per_fd
        
        print(f"Degradation cost (optimiser):   {df[deg_cols].sum().sum():,.2f} EUR")
        print(f"Degradation cost (tracker):     {deg_cost:,.2f} EUR")
        print(f"Net value:                      {df['cashflow'].sum() - deg_cost:,.2f} EUR")
    print(f"Energy charged:                     {df['charge_mw'].sum() * dt:,.2f} MWh")
    print(f"Energy discharged:                  {df['discharge_mw'].sum() * dt:,.2f} MWh")
 
    df.to_csv(path / "battery_schedule.csv")
    print("Schedule saved to battery_schedule.csv")

    if tracker:
        log = tracker.history()
        print(f"SOH at end:          {100 * tracker.soh:.3f} %  "
              f"(calendar f_d {tracker.f_cal:.4f}, cycle f_d {tracker.f_cyc:.4f})")
        print(f"Equivalent cycles:   {log['efc'].iloc[-1]:,.1f}")
        log.to_csv(path / "degradation_log.csv")
        tracker.cycles.to_csv(path / "degradation_cycles.csv", index=False)
        print("Saved degradation_log.csv and degradation_cycles.csv")

    
    if CONFIG["save_fig"]:
        figdir = Path(__file__).parent.parent / "Figures"
        this = (df, tracker)
        if other is None:          # perfect foresight: one run only
            label = "Degradation-aware" if CONFIG["degradation"]["enabled"] else "Degradation-ignorant"
            runs = {label: this}
        elif CONFIG["degradation"]["enabled"]:
            runs = {"Degradation-ignorant": other, "Degradation-aware": this}
        else:
            runs = {"Degradation-ignorant": this, "Degradation-aware": other}
        fig.make_plots(runs, dt, CONFIG, figdir)


if __name__ == "__main__":
    main()
# endregion