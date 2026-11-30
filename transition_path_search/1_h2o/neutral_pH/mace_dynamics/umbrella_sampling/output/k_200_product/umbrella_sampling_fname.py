"""
Umbrella sampling with MACE-OFF + PLUMED over a directory of .xyz windows.

Usage:
    python umbrella_sampling.py -i path/to/xyz_dir -o path/to/output_dir -k 4000

Optional:
    --steps 10000        MD steps per window
    --timestep 0.5       timestep in fs
    --start-index 0      number given to the first window in output filenames
"""
import argparse
import glob
import os
import re

import numpy as np
from ase import units
from ase.io import read
from ase.md import MDLogger
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.calculators.plumed import Plumed
from ase.constraints import FixAtoms, Hookean
from mace.calculators import mace_off

os.environ["PLUMED_KERNEL"] = "/workspace/plumed_env/lib/libplumedKernel.so"

def natural_key(path):
    """Sort so image_2.xyz comes before image_10.xyz."""
    name = os.path.basename(path)
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def parse_args():
    p = argparse.ArgumentParser(description="Run umbrella sampling windows from a directory of .xyz files.")
    p.add_argument("-i", "--input-dir", required=True,
                   help="Directory containing the .xyz files (one window per file).")
    p.add_argument("-o", "--output-dir", required=True,
                   help="Directory where all outputs (COLVAR, traj, logs) will be written.")
    p.add_argument("-k", "--kappa", type=float, required=True,
                   help="Umbrella restraint force constant (kJ/mol/A^2).")
    p.add_argument("--steps", type=int, default=10000,
                   help="MD steps per window (default: 10000 = 5 ps at 0.5 fs).")
    p.add_argument("--timestep", type=float, default=0.5,
                   help="Timestep in fs (default: 0.5).")
    p.add_argument("--start-index", type=int, default=0,
                   help="Number given to the first window in output filenames (default: 0).")
    p.add_argument("--target-from-filename", action="store_true",
                   help="Use the CV in the filename (cv_<X>_k_...) as the restraint center instead of the geometry's CV.")
    return p.parse_args()


def main():
    args = parse_args()

    xyz_files = sorted(glob.glob(os.path.join(args.input_dir, "*.xyz")), key=natural_key)
    if not xyz_files:
        raise SystemExit(f"No .xyz files found in {args.input_dir}")

    kappa = args.kappa
    total_steps = args.steps
    timestep = args.timestep

    traj_dir = os.path.join(args.output_dir, "traj_files")
    colvar_dir = os.path.join(args.output_dir, "colvar")
    log_dir = os.path.join(args.output_dir, "logs")
    for d in (traj_dir, colvar_dir, log_dir):
        os.makedirs(d, exist_ok=True)

    print(f"Found {len(xyz_files)} .xyz windows in {args.input_dir}")
    print(f"Outputs -> {args.output_dir} | kappa = {kappa} | steps = {total_steps} | dt = {timestep} fs")

    # Initialize MACE calculator (shared across all windows)
    calculator = mace_off(model="medium", device="cuda")

    for i, xyz_path in enumerate(xyz_files):
        win = i + args.start_index
        img = read(xyz_path)  # last frame if the file has several
        print(f"\n--- Window {win} ({i+1} of {len(xyz_files)}): {os.path.basename(xyz_path)} ---")

        # CVs from this geometry (0-based indices here = PLUMED 1-based atoms 5,7 and 5,22)
        pos = img.get_positions()
        d_break_val = np.linalg.norm(pos[4] - pos[6])
        d_form_val = np.linalg.norm(pos[4] - pos[21])
        geom_cv = d_break_val - d_form_val
        if args.target_from_filename:
            m = re.search(r"cv_(-?\d+(?:\.\d+)?)_k", os.path.basename(xyz_path))
            if not m:
                raise SystemExit(f"Cannot parse target CV from filename {xyz_path}")
            target_cv = float(m.group(1))
            print(f"d_break={d_break_val:.3f}, d_form={d_form_val:.3f} -> geometry CV={geom_cv:.3f}; Target CV (from filename)={target_cv:.3f}")
        else:
            target_cv = geom_cv
            print(f"d_break={d_break_val:.3f}, d_form={d_form_val:.3f} -> Target CV={target_cv:.3f}")

        # Constraints
        aspirin_indices = list(range(21))
        water_o_indices = [a.index for a in img if a.symbol == "O" and a.index >= 21]
        aspirin_com = img[aspirin_indices].get_center_of_mass()

        constraints = [FixAtoms(indices=[0])]
        constraints += [Hookean(a1=o_idx, a2=aspirin_com, rt=6.5, k=2.0) for o_idx in water_o_indices]
        img.set_constraint(constraints)

        MaxwellBoltzmannDistribution(img, temperature_K=300)

        tag = f"window_{win:03d}_cv_{target_cv:.2f}"
        colvar_filename = os.path.join(colvar_dir, f"COLVAR_{tag}.dat")
        traj_filename = os.path.join(traj_dir, f"traj_{tag}.traj")
        plumed_log = os.path.join(log_dir, f"plumed_{tag}.log")
        md_log = os.path.join(log_dir, f"md_{tag}.log")

        plumed_setup = [
            "UNITS LENGTH=A TIME=ps ENERGY=kj/mol",
            "d_break: DISTANCE ATOMS=5,7",
            "d_form: DISTANCE ATOMS=5,22",
            "cv: COMBINE ARG=d_break,d_form COEFFICIENTS=1.0,-1.0 PERIODIC=NO",
            f"restraint: RESTRAINT ARG=cv AT={target_cv:.4f} KAPPA={kappa}",
            "com_asp: COM ATOMS=1-21",
            "d_wat: DISTANCE ATOMS=com_asp,22",
            "uwall: UPPER_WALLS ARG=d_wat AT=6.0 KAPPA=100.0",
            f"PRINT STRIDE=10 ARG=cv,d_break,d_form,restraint.bias FILE={colvar_filename}",
        ]

        img.calc = Plumed(
            calc=calculator,
            input=plumed_setup,
            timestep=timestep * units.fs,
            kT=300 * units.kB,
            atoms=img,
            log=plumed_log,
        )

        dyn = Langevin(
            img,
            timestep=timestep * units.fs,
            temperature_K=300,
            friction=0.01 / units.fs,
            trajectory=traj_filename,
            loginterval=10,
        )
        logger = MDLogger(dyn, img, md_log, header=True, stress=False, peratom=False)
        dyn.attach(logger, interval=10)

        try:
            dyn.run(total_steps)
            print(f"Successfully finished window {win}")
        except Exception as e:
            print(f"Error encountered in window {win}: {e}")
        finally:
            # Flush/close PLUMED and the trajectory so files are complete before the next window
            try:
                img.calc.close()
            except Exception:
                pass
            if hasattr(dyn, "close"):
                dyn.close()


if __name__ == "__main__":
    main()
