"""Combine per-image JSON results with geometries into one ASE .traj."""
import json, os, sys
import numpy as np
from ase.io import read, Trajectory
from ase.calculators.singlepoint import SinglePointCalculator

images_xyz, results_dir, out_traj = sys.argv[1:4]
images = read(images_xyz, ":")
LEVEL = "r2SCAN-D4/vDZP/CPCM(water, eps=78.3553), GPU4PySCF, neutral singlet, grids.level=3"

missing, bad = [], []
with Trajectory(out_traj, "w") as tr:
    for i, at in enumerate(images):
        fn = os.path.join(results_dir, f"image_{i:03d}.json")
        if not os.path.exists(fn):
            missing.append(i); continue
        r = json.load(open(fn))
        if "error" in r:
            bad.append((i, r["error"])); continue
        a = at.copy()  # keeps the MD momenta carried by the input images
        a.info = dict(at.info)
        a.info.update(image=i, energy_hartree=r["energy_hartree"], dispersion_hartree=r["dispersion_hartree"],
                      scf_converged=r["converged"], nao=r["nao"], level_of_theory=LEVEL)
        a.calc = SinglePointCalculator(a, energy=r["energy_ev"])
        tr.write(a)

frames = read(out_traj, ":")
e = np.array([f.get_potential_energy() for f in frames])
cv = np.array([f.info["cv"] for f in frames])
conv = [f.info["scf_converged"] for f in frames]
print(f"wrote {len(frames)} frames to {out_traj}")
print(f"missing={missing} errors={bad} unconverged={[f.info['image'] for f in frames if not f.info['scf_converged']]}")
rel = (e - e.min()) * 96.485  # kJ/mol
imax = int(np.argmax(rel))
print(f"E range {e.min():.4f} .. {e.max():.4f} eV; max rel = {rel.max():.1f} kJ/mol at cv={cv[imax]:.3f}")
print(f"rel E at cv~-4: {rel[0]:.1f}, at cv~2: {rel[-1]:.1f} kJ/mol")
