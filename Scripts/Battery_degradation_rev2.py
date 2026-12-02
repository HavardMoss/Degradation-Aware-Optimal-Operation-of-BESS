'''
# rev 1: added stress functions and DegradationTracker class for rolling-horizon simulation.
# rev 2: added compressed history to DegredationTracker greatly decreasing rainflow counting for long times
 
Model: Xu et al. (2018), "Modeling of Lithium-Ion Battery Degradation for Cell Life Assessment"

future:
stress function for c rate
    NB! DOD stress was fitted to a fixed c rate
'''

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rainflow

import config as cfg

params = cfg.PARAMS
# --------------------------------------------------------------------------
# region Stress functions
# --------------------------------------------------------------------------

# eq 32 
def stress_dod(dod, p=params):
    dod = np.atleast_1d(np.asarray(dod, dtype=float))
    out = np.zeros_like(dod)
    pos = dod > 0
    if p["k_delta3"] is None:
        out[pos] = p["k_delta1"] * dod[pos] ** p["k_delta2"]
    else:
        out[pos] = 1.0 / (p["k_delta1"] * dod[pos] ** p["k_delta2"] + p["k_delta3"])
    return out


# eq 25
def stress_soc(soc, p=params):
    return np.exp(p["k_sigma"] * (np.asarray(soc, dtype=float) - p["sigma_ref"]))

# eq 22
def stress_temp(temp_c, p=params):
    T = np.asarray(temp_c, dtype=float) + 273.15
    T_ref = p["T_ref_c"] + 273.15
    return np.exp(p["k_T"] * (T - T_ref) * T_ref / T)

# eq 12
def capacity_loss(f_d, p=params):
    f_d = np.asarray(f_d, dtype=float)
    a, b = p["alpha_sei"], p["beta_sei"]
    return 1 - a * np.exp(-b * f_d) - (1 - a) * np.exp(-f_d)

# inverse eq 12
def f_d_from_soh(soh: float, p=params) -> float:
    """Inverse of Eq. 12: the linearised degradation f_d that gives this SOH.
    Found by bisection (the capacity loss increases monotonically with f_d).
    Find L from soh, instead of f_d"""
    target = 1 - soh
    if target <= 0:
        return 0.0
    lo, hi = 0.0, 1.0
    while capacity_loss(hi, p) < target:
        hi *= 2
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if capacity_loss(mid, p) < target:
            lo = mid
        else:
            hi = mid
    return hi
# endregion


# --------------------------------------------------------------------------
# region Ageing calculations
# --------------------------------------------------------------------------

# eq 19
def calendar_ageing(soc_start, soc_end, temp_c, dt: float, p=params) -> np.ndarray:
    soc_mean = 0.5 * (np.asarray(soc_start) + np.asarray(soc_end))
    return p["k_t"] * dt * 3600 * stress_soc(soc_mean, p) * stress_temp(temp_c, p)      # real calendar ageing slows down, this is handeled by the non-linear SEI equation
 
# eq 18
def cycle_ageing(soc_bound: np.ndarray, temp_c: np.ndarray, p=params) -> pd.DataFrame:
    rows = []
    for rng, mean, count, i_start, i_end in rainflow.extract_cycles(soc_bound):
        t_cycle = temp_c[i_start:max(i_end, i_start + 1)].mean()
        damage = (count * stress_dod(rng, p)[0] * stress_soc(mean, p)
                  * stress_temp(t_cycle, p))
        rows.append({"dod": rng, "mean_soc": mean, "count": count,
                     "i_start": i_start, "i_end": i_end,
                     "temp_c": t_cycle, "damage": float(damage)})
    return pd.DataFrame(rows, columns=["dod", "mean_soc", "count", "i_start",
                                       "i_end", "temp_c", "damage"])
# endregion

# --------------------------------------------------------------------------
# region Tracker
# --------------------------------------------------------------------------
class DegradationTracker:
    """Keeps the operating history and the accumulated degradation.
 
    Usage:
        tracker = DegradationTracker(CONFIG)
        soh = tracker.update(day_schedule, capacity_mwh, dt)   # after each committed day
        tracker.history()                                      # one row per update
        tracker.cycles                                         # rainflow cycles so far
    """
 
    def __init__(self, config: dict, p=params):
        deg = config["degradation"]
        self.p = p
        self.temp_default = deg.get("temperature_c", 25.0)
        self.f_d0 = f_d_from_soh(deg.get("soh_initial", 1.0), p)
 
        self.soc_bound = [config["soc_initial_frac"]]   # SOC fraction at step boundaries
        self.temp = []                                  # temperature per step
        self.f_cal = 0.0                                # accumulated calendar ageing
        self.f_cyc = 0.0                                # cycle ageing of the whole history
        self.cycles = cycle_ageing(np.array(self.soc_bound), np.array([]), p)
        self._log = []

        # Compressed history for rainflow. Only store SOC at reversal points + the last point
        self._rev_val = [config["soc_initial_frac"]]
        self._rev_idx = [0]                             # their index in soc_bound
        self._n = 1                                     # length of soc_bound

    @property
    def f_d(self) -> float:
        """Total linearised degradation (Eq. 3), including the starting value."""
        return self.f_d0 + self.f_cal + self.f_cyc
 
    @property
    def soh(self) -> float:
        """State of health = remaining capacity fraction (Eq. 12)."""
        return float(1 - capacity_loss(self.f_d, self.p))

    def update(self, day: pd.DataFrame, capacity_mwh: float, dt: float) -> float:
        """Add one committed period (e.g. one day) of operation and return the new SOH.
        day: schedule with a "soc_mwh" column (and optionally "temp_c").
        capacity_mwh: the capacity the optimiser used for this period."""
        soc = (day["soc_mwh"] / capacity_mwh).to_numpy(dtype=float)
        if "temp_c" in day.columns:
            temp = day["temp_c"].to_numpy(dtype=float)
        else:
            temp = np.full(len(day), self.temp_default)
 
        # 1) Calendar ageing for the new steps
        soc_start = np.concatenate([[self.soc_bound[-1]], soc[:-1]])
        self.f_cal += float(calendar_ageing(soc_start, soc, temp, dt, self.p).sum())
        self.soc_bound.extend(soc)
        self.temp.extend(temp)
        
        # 2) Update the compressed history, with reversals only
        vals = np.concatenate([self._rev_val, soc])
        idx = np.concatenate([self._rev_idx, np.arange(self._n, self._n + len(soc))])
        self._n += len(soc)
        keep = [i for i, _ in rainflow.reversals(vals)]
        self._rev_val, self._rev_idx = list(vals[keep]), list(idx[keep])

        # 3) Rainflow on the compressed series, damage for all cycles at once
        cyc = list(rainflow.extract_cycles(np.asarray(self._rev_val)))
        if cyc:
            # map and unzip the rainflow values 
            rng, mean, count, i0, i1 = map(np.asarray, zip(*cyc))
            ridx = np.asarray(self._rev_idx)
            i_start, i_end = ridx[i0.astype(int)], ridx[i1.astype(int)]         # full-history indices

            # mean temperature for each cycle, via a cumulative sum
            temp_all = np.asarray(self.temp)
            csum = np.concatenate([[0.0], np.cumsum(temp_all)])                 # cumulative temp with leading 0
            hi = np.minimum(np.maximum(i_end, i_start + 1), len(temp_all))      # end of temperature cycle (essentially i_end, but a safetynet)
            t_cycle = (csum[hi] - csum[i_start]) / np.maximum(hi - i_start, 1)  # mean temp of cycle

            damage = (count * stress_dod(rng, self.p) * stress_soc(mean, self.p)
                      * stress_temp(t_cycle, self.p))
            self.cycles = pd.DataFrame({"dod": rng, "mean_soc": mean, "count": count,
                                        "i_start": i_start, "i_end": i_end,
                                        "temp_c": t_cycle, "damage": damage})
        self.f_cyc = float(self.cycles["damage"].sum())

        # 4) SOH from the total f_d
        self._log.append({
            "time": day.index[-1],
            "capacity_mwh": capacity_mwh,
            "f_cal": self.f_cal,
            "f_cyc": self.f_cyc,
            "f_d": self.f_d,
            "soh": self.soh,
            "efc": float((self.cycles["count"] * self.cycles["dod"]).sum()),
        })
        return self.soh
 
    def history(self) -> pd.DataFrame:
        """One row per update: capacity used, degradation parts, SOH and equivalent full cycles."""
        return pd.DataFrame(self._log).set_index("time")
# endregion