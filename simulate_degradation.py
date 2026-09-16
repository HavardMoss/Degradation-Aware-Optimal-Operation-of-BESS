"""
simulate_degradation.py
-------------------------
Reads a battery operating-profile CSV (timestamp, t_hours, temperature_C,
current_A, soc) and simulates capacity fade (SOH) using a semi-empirical
calendar + cycling aging model with a dual-Arrhenius temperature dependence.

MODEL STRUCTURE (loosely following Schmalstieg et al. 2014 / Xu et al. 2018):

    Q_loss_calendar = k_cal * (virtual_time)^z_cal
    Q_loss_cycling  = k_cyc * (virtual_throughput)^z_cyc
    SOH = 1 - Q_loss_calendar - Q_loss_cycling

"virtual time" / "virtual throughput" are stress-weighted accumulators:
each timestep's raw contribution (dt, or Ah throughput) is scaled by a
temperature/SOC severity factor before being added. This lets the
underlying power-law equations handle time-varying operating conditions
without needing to re-derive a closed-form solution for every possible
profile shape.

>>> THIS IS A STARTING POINT, NOT A VALIDATED MODEL <<<
The coefficients in CalendarParams / CyclingParams are illustrative.
Replace them with values fitted/reported in a specific paper once you've
picked one to match your target cell chemistry (see the papers discussed
in conversation: Schmalstieg et al. 2014, Xu et al. 2018, Petit et al. 2016).
"""

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

R_GAS = 8.314  # J/(mol*K)


@dataclass
class CalendarParams:
    # Calibrated so ~1 year at 25C / 50% SOC gives a few % calendar loss --
    # illustrative only, replace with fitted values from a chosen paper.
    k_cal: float = 0.0003      # pre-factor, tune to reference conditions
    z_cal: float = 0.5         # time exponent (0.5 = sqrt(t), diffusion-limited SEI growth)
    Ea_high: float = 50000.0   # J/mol, activation energy ABOVE T_ref (SEI-growth regime)
    Ea_low: float = 35000.0    # J/mol, activation energy BELOW T_ref (Li-plating regime)
    T_ref_C: float = 25.0
    soc_ref: float = 0.5
    soc_sensitivity: float = 0.6   # higher SOC -> faster calendar fade (linear term)


@dataclass
class CyclingParams:
    # Calibrated so ~900 equivalent full cycles/year gives a single-digit
    # % cycling loss -- illustrative only, replace with fitted values.
    k_cyc: float = 4.5e-6
    z_cyc: float = 0.8         # sub-linear throughput exponent
    Ea_cyc: float = 30000.0    # J/mol, single Arrhenius law for the cycling term
    T_ref_C: float = 25.0


def arrhenius_factor_dual(T_celsius, T_ref_C, Ea_high, Ea_low):
    """Dual-regime Arrhenius severity factor. Equals 1.0 at T_ref_C."""
    T_k = T_celsius + 273.15
    T_ref_k = T_ref_C + 273.15
    if T_celsius >= T_ref_C:
        return math.exp((Ea_high / R_GAS) * (1 / T_ref_k - 1 / T_k))
    else:
        return math.exp((Ea_low / R_GAS) * (1 / T_k - 1 / T_ref_k))


def arrhenius_factor(T_celsius, T_ref_C, Ea):
    """Standard single Arrhenius severity factor. Equals 1.0 at T_ref_C."""
    T_k = T_celsius + 273.15
    T_ref_k = T_ref_C + 273.15
    return math.exp((Ea / R_GAS) * (1 / T_ref_k - 1 / T_k))


class BatteryDegradationModel:
    """Stateful degradation model. Call .step() once per timestep."""

    def __init__(self, capacity_nominal_ah, cal_params: CalendarParams, cyc_params: CyclingParams, soh_initial=1.0):
        self.capacity_nominal = capacity_nominal_ah
        self.cal = cal_params
        self.cyc = cyc_params

        self.virtual_time_h = 0.0         # stress-weighted "equivalent" calendar hours
        self.virtual_throughput_ah = 0.0  # stress-weighted "equivalent" Ah throughput

        self.q_loss_cal = 0.0
        self.q_loss_cyc = 0.0
        self.soh = soh_initial

    def step(self, temperature_c, current_a, soc, dt_hours):
        # --- calendar aging severity ---
        f_T_cal = arrhenius_factor_dual(
            temperature_c, self.cal.T_ref_C, self.cal.Ea_high, self.cal.Ea_low
        )
        f_soc_cal = max(1.0 + self.cal.soc_sensitivity * (soc - self.cal.soc_ref), 0.0)
        self.virtual_time_h += dt_hours * f_T_cal * f_soc_cal

        # --- cycling aging severity ---
        f_T_cyc = arrhenius_factor(temperature_c, self.cyc.T_ref_C, self.cyc.Ea_cyc)
        ah_increment = abs(current_a) * dt_hours
        self.virtual_throughput_ah += ah_increment * f_T_cyc

        # --- evaluate power-law equations on the accumulated virtual stress ---
        self.q_loss_cal = self.cal.k_cal * (self.virtual_time_h ** self.cal.z_cal)
        self.q_loss_cyc = self.cyc.k_cyc * (self.virtual_throughput_ah ** self.cyc.z_cyc)

        self.soh = max(1.0 - self.q_loss_cal - self.q_loss_cyc, 0.0)
        return self.soh


def run_simulation(csv_path, capacity_nominal_ah=100.0,
                    cal_params=None, cyc_params=None,
                    output_csv="degradation_results.csv", soh_initial=1.0):
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])

    cal_params = cal_params or CalendarParams()
    cyc_params = cyc_params or CyclingParams()
    model = BatteryDegradationModel(capacity_nominal_ah, cal_params, cyc_params, soh_initial=soh_initial)

    n = len(df)
    soh_hist = np.empty(n)
    q_cal_hist = np.empty(n)
    q_cyc_hist = np.empty(n)

    t_hours = df["t_hours"].to_numpy()
    dt_hours = np.diff(t_hours, prepend=2 * t_hours[0] - t_hours[1])
    dt_hours[dt_hours <= 0] = t_hours[1] - t_hours[0]  # guard the first step

    temps = df["temperature_C"].to_numpy()
    currents = df["current_A"].to_numpy()
    socs = df["soc"].to_numpy()

    for i in range(n):
        soh = model.step(
            temperature_c=temps[i],
            current_a=currents[i],
            soc=socs[i],
            dt_hours=dt_hours[i],
        )
        soh_hist[i] = soh
        q_cal_hist[i] = model.q_loss_cal
        q_cyc_hist[i] = model.q_loss_cyc

    df["soh"] = soh_hist
    df["q_loss_calendar"] = q_cal_hist
    df["q_loss_cycling"] = q_cyc_hist
    df["capacity_remaining_ah"] = capacity_nominal_ah * soh_hist

    df.to_csv(output_csv, index=False)

    print(f"Simulation complete over {n} timesteps ({t_hours[-1]/24:.1f} days).")
    print(f"  Final SOH:        {soh_hist[-1]:.4f}")
    print(f"  Calendar loss:    {q_cal_hist[-1]:.4f}")
    print(f"  Cycling loss:     {q_cyc_hist[-1]:.4f}")
    print(f"Results written to {output_csv}")
    return df


def plot_results(df, output_png="degradation_plot.png"):
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

    axes[0].plot(df["t_hours"] / 24, df["soh"], color="tab:blue")
    axes[0].set_ylabel("SOH")
    axes[0].set_title("Battery State of Health over time")

    axes[1].plot(df["t_hours"] / 24, df["q_loss_calendar"], label="Calendar loss")
    axes[1].plot(df["t_hours"] / 24, df["q_loss_cycling"], label="Cycling loss")
    axes[1].set_ylabel("Capacity loss fraction")
    axes[1].legend()

    axes[2].plot(df["t_hours"] / 24, df["temperature_C"], color="tab:red", alpha=0.7)
    axes[2].set_ylabel("Temperature (C)")
    axes[2].set_xlabel("Time (days)")

    fig.tight_layout()
    fig.savefig(output_png, dpi=150)
    print(f"Plot saved to {output_png}")


if __name__ == "__main__":
    results_df = run_simulation("battery_profile.csv", soh_initial=0.9)
    plot_results(results_df)
