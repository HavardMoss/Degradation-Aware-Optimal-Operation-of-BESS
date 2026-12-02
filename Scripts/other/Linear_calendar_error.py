"""Practical check of the calendar tangent-cut approximation.
 
Reads the schedule from a model run (Data/battery_schedule.csv, written by
Battery_optimization_rev6.py) and compares, step by step:
  - z_cal:  the calendar cost the LP used (column deg_cost_cal)
  - true:   the calendar cost from the exact Xu equation, evaluated on the SOC path the LP chose
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
 
# Find the repo's Scripts folder by walking up from this file, so it runs from any subfolder
here = Path(__file__).resolve().parent
repo = next(d for d in [here, *here.parents] if (d / "Scripts").is_dir())
sys.path.insert(0, str(repo / "Scripts"))
import Battery_degradation_rev2 as degradation
from config import CONFIG
from Battery_optimization_rev6 import degradation_coefficients
 
schedule = Path(sys.argv[1]) if len(sys.argv) > 1 else repo / "Data" / "battery_schedule.csv"
df = pd.read_csv(schedule, index_col=0, parse_dates=True)
if "deg_cost_cal" not in df.columns:
    sys.exit("No deg_cost_cal column: run the model with degradation and calendar_cost enabled.")
 
deg = CONFIG["degradation"]
dt = CONFIG["timestep"] / 60
temp = deg.get("temperature_c", 25.0)
cost_per_fd = degradation_coefficients(CONFIG, dt)["cost_per_fd"]
 
# SOC as a fraction of the capacity the LP used in that step (the LP works per unit of capacity)
cap = df["capacity_mwh"] if "capacity_mwh" in df.columns else CONFIG["capacity_mwh"]
soc_end = df["soc_mwh"] / cap
soc_start_mwh = df["soc_mwh"].shift(1).fillna(CONFIG["soc_initial_frac"] * CONFIG["capacity_mwh"])
soc_start = (soc_start_mwh / cap).clip(upper=CONFIG["soc_max_frac"])
 
true = cost_per_fd * degradation.calendar_ageing(soc_start.to_numpy(), soc_end.to_numpy(), temp, dt)
z = df["deg_cost_cal"].to_numpy()
 
rel = (true - z) / true
print(f"Steps compared:              {len(df):,}")
print(f"Total calendar cost, LP:     {z.sum():,.2f} EUR")
print(f"Total calendar cost, exact:  {true.sum():,.2f} EUR")
print(f"Total error:                 {100 * (true.sum() - z.sum()) / true.sum():.3f} %")
print(f"Mean error per step:         {100 * rel.mean():.3f} %")
print(f"Max error per step:          {100 * rel.max():.3f} %")
print(f"Min error per step:          {100 * rel.min():.3f} %   (should be >= 0 up to rounding)")
 