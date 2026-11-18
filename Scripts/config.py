CONFIG = {
    # Battery
    "capacity_mwh": 10.0,                   # usable energy capacity
    "p_charge_max_mw": 5.0,                 # max charging power (grid side)
    "p_discharge_max_mw": 5.0,              # max discharging power (grid side)
    "eta_charge": 0.95,                     # charging efficiency (grid -> battery)
    "eta_discharge": 0.95,                  # discharging efficiency (battery -> grid)
    "soc_min_frac": 0.05,                   # min SOC as fraction of capacity
    "soc_max_frac": 1,                      # max SOC as fraction of capacity
    "soc_initial_frac": 0.50,               # starting SOC as fraction of capacity
    "self_discharge_pct_per_month": 1.5,    # % of capacity lost per month at SOC_ref
    "self_discharge_soc_ref": 0.5,          # reference SOC where the factor is 1
    "self_discharge_soc_slope": 2,          # 0 = constant, 1/SOC_ref = proportional to soc
    "end_soc_equals_start": False,          # SOC must end at same value as start
    "sim_ch_dis": True,                     # simultaneous charge and discharge

    # Information available to the optimiser
    "Perfect_Foresight": "False",       # "False": prices for tomorrow are released at given time
                                        # "True": all prices known from the start, good benchmark
    "price_release_time": "13",         # local time when next-day prices become available

    # Data
    "timestep": 5,                      # timestep in minutes
    "solver": "gurobi_direct",          # or "glpk", "cbc", "gurobi", ...

    # plots
    "save_fig": True,
    "zoom_weeks": ["2025-07-07", "2025-11-03"],

    "degradation": {
        # penalty settings you already have (if any)
        "enabled": True,
        "cycle_cost": True,
        "calendar_cost": True,
        "battery_cost_eur_per_mwh": 60_000,
        # new: SOH tracking
        "track_soh": True,
        "temperature_c": 25.0,
        "soh_initial": 1.0,
        "eol_soh": 0.80,
        "stop_at_eol": False,
        "n_segments": 10,                       # number of depth segments for cycle cost
        "n_calendar_cuts": 8,                   # tangent cuts for the SOC stress exponential
},


}

# Xu et al. Table I (LMO cell)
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