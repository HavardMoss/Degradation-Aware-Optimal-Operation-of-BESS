"""True DoD stress vs the LP's 16-segment linearisation (Xu LMO parameters)."""
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, sys.argv[1])          # path to the repo's Scripts folder
import config as cfgmod

p = cfgmod.XU_PARAMS
J = 16

def phi(d):
    d = np.atleast_1d(np.asarray(d, float))
    out = np.zeros_like(d)
    pos = d > 0
    out[pos] = 1.0 / (p["k_delta1"] * d[pos] ** p["k_delta2"] + p["k_delta3"])
    return out

norm = phi(1.0)[0]                       # plot relative to one full 100 % cycle
d = np.linspace(0, 1, 2001)
true = phi(d) / norm

bp = np.linspace(0, 1, J + 1)
phi_bp = phi(bp) / norm
slope = np.diff(phi_bp) * J              # = seg_cost / (C * S_T), per unit energy

# Intended: buckets used in order 0,1,2,... -> linear interpolation of Phi at breakpoints
interp = np.interp(d, bp, phi_bp)

# What the LP actually does: cheapest bucket first (slopes sorted ascending)
order = np.argsort(slope)
sorted_slope = slope[order]
cum = np.concatenate([[0], np.cumsum(sorted_slope / J)])
lp = np.interp(d, bp, cum)

BLUE, ORANGE, AQUA, INK, INK2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, (a1, ins, a2) = plt.subplots(1, 3, figsize=(15, 4.4))

# Left: total damage of one cycle vs depth
a1.plot(100 * d, true, color=INK, lw=2, label="True Φ(d) (stress_dod)")
a1.plot(100 * d, interp, color=BLUE, lw=2, ls="--", label="Piecewise-linear, buckets in order")
a1.plot(100 * d, lp, color=ORANGE, lw=2, ls=":", label="LP, cheapest bucket first")
a1.plot(100 * bp, phi_bp, "o", color=BLUE, ms=4)
a1.set_xlabel("Cycle depth (%)")
a1.set_ylabel("Damage per cycle  (relative to one 100 % cycle)")
a1.set_title("Cumulative cycle damage vs depth", color=INK)
a1.grid(color="#e6e6e6", lw=0.8); a1.set_xlim(0, 100); a1.set_ylim(0, 1.02)
a1.legend(frameon=False, loc="upper left")

# Inset: zoom on shallow cycles where the two approximations differ
m = d <= 0.30
ins.plot(100 * d[m], true[m], color=INK, lw=1.5)
ins.plot(100 * d[m], interp[m], color=BLUE, lw=1.5, ls="--")
ins.plot(100 * d[m], lp[m], color=ORANGE, lw=1.5, ls=":")
ins.set_xlim(0, 30); ins.set_ylim(0, true[m].max() * 1.05)
ins.grid(color="#e6e6e6", lw=0.8); ins.set_xlabel("Cycle depth (%)")
ins.set_title("Zoom: shallow cycles (0–30 %)", color=INK)

# Right: marginal cost per unit of discharged energy (what seg_cost encodes)
dd = d[1:]
dphi = np.gradient(true, d)[1:]
a2.plot(100 * dd, dphi, color=INK, lw=2, label="True slope dΦ/dd")
a2.stairs(slope, 100 * bp, color=BLUE, lw=2, ls="--", label="seg_cost[j] (bucket j)")
a2.set_xlabel("Cycle depth (%)")
a2.set_ylabel("Marginal damage per unit energy  (relative)")
a2.set_title("Marginal cost: what each bucket charges", color=INK)
a2.set_xlim(0, 100); a2.set_ylim(0, 3.6)
a2.grid(color="#e6e6e6", lw=0.8)
a2.annotate("bucket 0 dearer than 1–3\n(Φ concave near 0) → LP skips it",
            xy=(3, slope[0]), xytext=(18, 1.6), fontsize=8.5, color=INK2,
            arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
a2.legend(frameon=False, loc="upper left")

fig.tight_layout()
fig.savefig(sys.argv[2], dpi=160)

# Print a few numbers
for dep in (0.05, 0.1, 0.2, 0.5, 0.8, 1.0):
    i = int(round(dep * 2000))
    print(f"d={dep:4.2f}  true={true[i]:.4f}  interp={interp[i]:.4f} ({100*(interp[i]/true[i]-1):+5.1f}%)"
          f"  LP={lp[i]:.4f} ({100*(lp[i]/true[i]-1):+5.1f}%)")
