"""
# rev 1: includes all inital data loading, optimization and plotting
# rev 2: includes option for day ahead knowledge or perfect knowledge, slight changes to model and added functions in region run
# rev 3: self discharge and overhaul to structure
# rev 4: degredation tracker on SoH added

notes:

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

from pathlib import Path

# libraries
import pandas as pd
import pyomo.environ as pyo

# Scripts
import config as cfg
import Battery_degradation_rev1 as degradation
import Build_figures as fig
 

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
def build_model(prices: pd.Series, dt: float, cfg: dict,
                soc0: float, enforce_end_soc: bool) -> pyo.ConcreteModel:

    cap = cfg["capacity_mwh"]
    m = pyo.ConcreteModel()

    m.T = pyo.RangeSet(0, len(prices) - 1)
    m.price = pyo.Param(m.T, initialize=dict(enumerate(prices.values)))

    # Decision variables
    m.p_ch = pyo.Var(m.T, bounds=(0, cfg["p_charge_max_mw"]))
    m.p_dis = pyo.Var(m.T, bounds=(0, cfg["p_discharge_max_mw"]))
    m.soc = pyo.Var(m.T, bounds=(cfg["soc_min_frac"] * cap, cfg["soc_max_frac"] * cap))
    
    # SOC balance with efficiencies and self discharge
    def soc_balance(m, t):    
        prev = soc0 if t == m.T.first() else m.soc[t - 1]
        self_dis = self_discharge(prev, cfg, dt)
        return m.soc[t] == prev - self_dis\
            + m.p_ch[t]  * dt * cfg["eta_charge"] \
            - m.p_dis[t] * dt / cfg["eta_discharge"]
    m.soc_balance = pyo.Constraint(m.T, rule=soc_balance)

    # end SoC must be more or equal to initial SoC
    if enforce_end_soc:
        m.end_soc = pyo.Constraint(expr=m.soc[m.T.last()] >= cfg["soc_initial_frac"] * cap)

    # Whether simultaneous charging and discharging is allowed
    if not cfg["sim_ch_dis"]:
        m.is_ch = pyo.Var(m.T, domain=pyo.Binary)
        m.ch_lim = pyo.Constraint(
            m.T, rule=lambda m, t: m.p_ch[t] <= cfg["p_charge_max_mw"] * m.is_ch[t])
        m.dis_lim = pyo.Constraint(
            m.T, rule=lambda m, t: m.p_dis[t] <= cfg["p_discharge_max_mw"] * (1 - m.is_ch[t]))

    # Objective: maximise arbitrage revenue
    m.profit = pyo.Objective(
        expr=sum(m.price[t] * (m.p_dis[t] - m.p_ch[t]) * dt for t in m.T),
        sense=pyo.maximize,
    )
    return m

def self_discharge(soc_prev, cfg: dict, dt: float):
    """Self-discharge in MWh during one step, linear in the SOC at the start of the step:
    loss = r_h * dt * cap * (1 + k * (SOC - SOC_ref))"""
    cap = cfg["capacity_mwh"]
    r_h = cfg["self_discharge_pct_per_month"] / 100 / (365.25 * 24 / 12)
    k = cfg["self_discharge_soc_slope"]
    ref = cfg["self_discharge_soc_ref"]
    return r_h * dt * cap * (1 + k * (soc_prev / cap - ref))

# endregion

# --------------------------------------------------------------------------
# region Run
# --------------------------------------------------------------------------
def solve(m: pyo.ConcreteModel, cfg: dict) -> None:
    solver = pyo.SolverFactory(cfg["solver"])
    result = solver.solve(m, tee=cfg.get("solver_log", False), load_solutions=True) 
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
    return df.round(4)
 
# does not work for initial soh != 1
def run_perfect_foresight(prices: pd.Series, dt: float, cfg: dict) -> pd.DataFrame:
    """One optimisation over the whole dataset (all prices known in advance)."""
    soc0 = cfg["soc_initial_frac"] * cfg["capacity_mwh"]
    m = build_model(prices, dt, cfg, soc0, enforce_end_soc=cfg["end_soc_equals_start"])
    solve(m, cfg)
    return results_frame(m, prices, dt)
 
 
def run_day_ahead(prices: pd.Series, dt: float, cfg: dict, verbose=True) -> pd.DataFrame:
    """Rolling horizon. At each decision time the model is optimised over all prices
    published so far (from now until the end of tomorrow); only the decisions up to
    the next decision time are kept. The next optimisation starts from the SOC
    reached at that point. It is assumed that the first day's prices are known
    when the data starts."""
    times = [t for t in prices.index if t.hour == int(cfg["price_release_time"]) and t.minute == 0]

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
 
    for k, t in enumerate(times):
        horizon_end = t.normalize() + pd.DateOffset(days=2)
        window = prices[(prices.index >= t) & (prices.index < horizon_end)]
        is_last = k == len(times) - 1
        reaches_end = window.index[-1] == prices.index[-1]
 
        m = build_model(window, dt, run_cfg, soc0,
                        enforce_end_soc=cfg["end_soc_equals_start"] and reaches_end)
        solve(m, cfg)
        res = results_frame(m, window, dt)
 
        # Keep decisions until the next decision time (or everything in the last window)
        keep = res if is_last else res[res.index < times[k + 1]]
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


    if CONFIG["Perfect_Foresight"] == "True":
        print("Perfect foresight: optimising over the whole dataset at once")
        df = run_perfect_foresight(prices, dt, CONFIG)
        tracker = None
        if CONFIG["degradation"]["track_soh"]:
            # One solve, so no capacity feedback: assess the whole schedule afterwards
            tracker = degradation.DegradationTracker(CONFIG)
            tracker.update(df, CONFIG["capacity_mwh"], dt)
    else:
        print(f"Day-ahead: prices for the next day released at {CONFIG['price_release_time']}")
        df, tracker = run_day_ahead(prices, dt, CONFIG)
    df = df.round(4)

    # print(df.to_string())
    print(f"\nTotal profit:      {df['cashflow'].sum():,.2f}")
    print(f"Energy charged:      {df['charge_mw'].sum() * dt:,.2f} MWh")
    print(f"Energy discharged:   {df['discharge_mw'].sum() * dt:,.2f} MWh")
 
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
        fig.make_plots(df, dt, CONFIG, Path(__file__).parent.parent / "Figures")


if __name__ == "__main__":
    main()
# endregion
