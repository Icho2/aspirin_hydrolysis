"""Pick 2 frames per string production window; compute bare MACE-OFF energies/forces (no PLUMED bias, no walls).

Frames come from the second half of each trajectory. Order: frame A of every window first, then frame B,
so a partial DFT run still covers the whole path. Writes frames.npz.
"""
import glob, re
import numpy as np
import torch
from ase.io import read
from mace.calculators import mace_off

torch.set_num_threads(6)
files = sorted(glob.glob("windows_string/traj_files/traj_window_2*.traj"))
pos, meta = [], []
for frac in (0.60, 0.95):
    for f in files:
        win, c1, c2 = re.search(r"window_(\d+)_cv1_(\S+)_cv2_(\S+)\.traj", f).groups()
        a = read(f, index=":")
        a = a[int(frac * (len(a) - 1))]
        pos.append(a.positions.copy())
        d = a.get_distance
        meta.append((int(win), d(6, 10) - d(6, 25), d(21, 23) - d(21, 10), d(6, 10), d(21, 10)))
symbols = a.get_chemical_symbols()

calc = mace_off(model="medium", device="cpu", default_dtype="float64")
a = a.copy(); a.set_constraint(); a.calc = calc
E, F = [], []
for k, p in enumerate(pos):
    a.positions = p
    E.append(a.get_potential_energy()); F.append(a.get_forces())
    if k % 40 == 0: print(k, E[-1], flush=True)
np.savez("dft_check/frames.npz", symbols=symbols, positions=np.array(pos), meta=np.array(meta),
         E_mace=np.array(E), F_mace=np.array(F))
print("saved", len(pos))
