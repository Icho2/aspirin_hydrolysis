"""DFT (wB97M-D3BJ/def2-TZVPPD, charge +1) vs MACE-OFF23 medium on 318 frames along the string."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
d, r = np.load("dft_check/frames.npz"), np.load("dft_check/dft_results.npz")
win, cv1, cv2, rCO6, rCOw = d["meta"].T
ref = win < 2020                                   # reactant windows: both methods zeroed here
Em, Ed = d["E_mace"] - d["E_mace"][ref].mean(), r["E_dft"] - r["E_dft"][ref].mean()
err = Ed - Em
z = np.loadtxt("string/prod/centres.txt")
s = np.r_[0, np.cumsum(np.hypot(*np.diff(z, axis=0).T))][(win - 2000).astype(int)]

half = 0.25
xs = np.linspace(s.min(), s.max(), 120)
sel = [np.abs(s - x) < half for x in xs]
mean = np.array([err[m].mean() for m in sel])
sem = np.array([err[m].std(ddof=1) / np.sqrt(m.sum()) for m in sel])

INK, INK2, BLUE, ORANGE, GRID = "#191919", "#666666", "#257de0", "#f47230", "#e7e7e7"
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": "#c2c2c2", "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw=dict(width_ratios=[1, 1.5]))
lo, hi = min(Em.min(), Ed.min()) - .1, max(Em.max(), Ed.max()) + .1
a.plot([lo, hi], [lo, hi], color=INK2, lw=1, zorder=1)
a.text(hi - .05, hi - .2, "perfect agreement", ha="right", va="bottom", color=INK2, fontsize=9, rotation=45, rotation_mode="anchor")
a.scatter(Em, Ed, s=28, color=BLUE, alpha=.65, edgecolor="white", lw=.6, zorder=2)
a.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel="MACE-OFF energy (eV)", ylabel="DFT energy (eV)")
a.set_title(f"Energies relative to reactant\nMAE {np.abs(err).mean():.2f} eV, r = {np.corrcoef(Em, Ed)[0,1]:.2f}, n = {len(err)}", loc="left", fontsize=11)
b.axhline(0, color=INK2, lw=1)
b.scatter(s, err, s=24, color=BLUE, alpha=.4, edgecolor="white", lw=.5, label="one frame")
b.fill_between(xs, mean - 1.96 * sem, mean + 1.96 * sem, color=ORANGE, alpha=.25, lw=0)
b.plot(xs, mean, color=ORANGE, lw=2, label="local average (95% CI)")
top = err.max() + .12
def at(mask): return s[mask].mean()
STAGES = [("reactant", 2000, 2020), ("ester O\nprotonated", 2046, 2062), ("acylium", 2080, 2110),
          ("water\nadds", 2113, 2123), ("O–C bond\nformed", 2126, 2141), ("product", 2148, 2159)]
print("stage,mean_error_eV")
for lab, w0, w1 in STAGES:
    m = (win >= w0) & (win < w1)
    b.axvspan(s[m].min(), s[m].max(), color="#000000", alpha=.035, lw=0)
    b.text(at(m), top, lab, ha="center", va="bottom", fontsize=9, color=INK)
    print(f"{lab.replace(chr(10), ' ')},{err[m].mean():.2f}")
b.set_ylim(err.min() - .3, top + .28)
b.set(xlabel="position along the path (Å)", ylabel="DFT − MACE-OFF (eV)")
b.grid(axis="y", color=GRID, lw=.7); b.set_axisbelow(True)
b.set_title("MACE-OFF error along the path", loc="left", fontsize=11)
b.legend(frameon=False, loc="lower left", fontsize=9, ncol=2)
fig.tight_layout(); fig.savefig("dft_check/dft_vs_mace.png", dpi=200, bbox_inches="tight")
