"""
generate_data.py
-----------------
Creates a synthetic battery operating-profile CSV (timestamp, temperature,
current, SOC) to use as input for simulate_degradation.py.

DESIGN: temperature and current are each produced by a small function of
t_hours. To change the input scenario, just point `temperature_fn` /
`current_fn` at a different function below (or write your own with the
same signature) -- nothing else in the script needs to change.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------
DURATION_DAYS = 365           # total simulated duration
DT_MINUTES = 15                # timestep resolution
CAPACITY_NOMINAL_AH = 100.0    # nominal battery capacity [Ah]
SOC_MIN, SOC_MAX = 0.0, 1.0  # SOC limits (0-1)
SOC_INITIAL = 0.50
OUTPUT_CSV = "battery_profile.csv"


# ---------------------------------------------------------------
# 2. TEMPERATURE PROFILES  (pick ONE, or write your own)
#    Signature: f(t_hours: np.ndarray) -> temperature in degrees C
# ---------------------------------------------------------------
def flat_temperature(t_hours, T=25.0):
    return np.full_like(t_hours, T, dtype=float)


def sinusoidal_temperature(t_hours, mean=15.0, seasonal_amp=10.0, daily_amp=3.0):
    """Seasonal sinusoid (yearly period) with a smaller daily sinusoid on top."""
    seasonal = seasonal_amp * np.sin(2 * np.pi * t_hours / (24 * 365))
    daily = daily_amp * np.sin(2 * np.pi * t_hours / 24)
    return mean + seasonal + daily


# <-- Pick which temperature profile to use -->
temperature_fn = sinusoidal_temperature


# ---------------------------------------------------------------
# 3. CURRENT / CYCLING PROFILES (pick ONE, or write your own)
#    Signature: f(t_hours: np.ndarray) -> current in Amps
#    Convention: positive = charging, negative = discharging
# ---------------------------------------------------------------
def daily_arbitrage_current(t_hours, charge_A=40.0, discharge_A=-40.0):
    """
    Simple daily arbitrage-like square wave:
    charge 00:00-06:00, idle, discharge 14:00-20:00, idle.
    """
    hour_of_day = t_hours % 24
    current = np.zeros_like(t_hours, dtype=float)
    current[(hour_of_day >= 0) & (hour_of_day < 6)] = charge_A
    current[(hour_of_day >= 14) & (hour_of_day < 20)] = discharge_A
    return current


def sinusoidal_current(t_hours, amplitude_A=30.0, period_hours=24.0):
    return amplitude_A * np.sin(2 * np.pi * t_hours / period_hours)


# <-- Pick which current profile to use -->
current_fn = daily_arbitrage_current


# ---------------------------------------------------------------
# 4. BUILD THE TIME SERIES
# ---------------------------------------------------------------
def build_profile():
    dt_hours = DT_MINUTES / 60.0
    n_steps = int(DURATION_DAYS * 24 / dt_hours)
    t_hours = np.arange(n_steps) * dt_hours

    temperature = temperature_fn(t_hours)
    raw_current = current_fn(t_hours)

    # Coulomb counting to get SOC, with a simple cutoff: once SOC hits a
    # limit, current for that step is clipped to zero (crude charge/
    # discharge cutoff, good enough for a first pass).
    soc = np.empty(n_steps)
    clipped_current = np.empty(n_steps)
    soc[0] = SOC_INITIAL

    for i in range(n_steps):
        i_current = raw_current[i]
        if i > 0:
            d_soc = clipped_current[i - 1] * dt_hours / CAPACITY_NOMINAL_AH
            soc[i] = soc[i - 1] + d_soc

        if soc[i] >= SOC_MAX and i_current > 0:
            i_current = 0.0
            soc[i] = SOC_MAX
        elif soc[i] <= SOC_MIN and i_current < 0:
            i_current = 0.0
            soc[i] = SOC_MIN

        clipped_current[i] = i_current

    timestamps = pd.date_range("2024-01-01", periods=n_steps, freq=f"{DT_MINUTES}min")

    df = pd.DataFrame({
        "timestamp": timestamps,
        "t_hours": t_hours,
        "temperature_C": temperature,
        "current_A": clipped_current,
        "soc": soc,
    })
    return df


if __name__ == "__main__":
    df = build_profile()
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote {len(df)} rows to {OUTPUT_CSV}")
    print(df.head())
    print("...")
    print(df.describe())
