"""
2D umbrella sampling with MACE-OFF + PLUMED over a directory of .xyz windows.

CVs (0-based ASE indices; PLUMED is 1-based):
    cv1 = r(6,10)  - r(6,25)    ester C10-O6 breaks, O6 takes H25 from hydronium
    cv2 = r(21,23) - r(21,10)   water O21-H23 breaks, O21-C10 bond forms
    plus a wall keeping H23 bonded to some oxygen (no bare proton)

Each window is restrained at the (cv1, cv2) of its starting geometry.

Usage:
    python umbrella_sampling.py -i path/to/xyz_dir -o path/to/output_dir -k 200

Optional:
    --kappa2 K           force constant on cv2 (default: same as -k)
    --steps 10000        MD steps per window
    --timestep 0.5       timestep in fs
    --start-index 0      number given to the first window in output filenames
    --shard i --nshards n   run every n-th window starting at i (parallel processes)
    --device cuda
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

_LOCAL_KERNEL = "/home/ichop/software/plumed-2.10.0/src/lib/libplumedKernel.so"
os.environ.setdefault(
    "PLUMED_KERNEL",
    _LOCAL_KERNEL if os.path.exists(_LOCAL_KERNEL)
    else os.path.join(os.environ.get("CONDA_PREFIX", "/opt/mm/envs/us"), "lib/libplumedKernel.so"),
)

# ---- CV definitions (0-based) ----
CV1_BREAK = (6, 10)    # ester O6 - acyl C10
CV1_FORM = (6, 25)     # ester O6 - hydronium H25
CV2_BREAK = (21, 23)   # water O21 - H23   (change to (21, 22) to use the other hydrogen)
CV2_FORM = (21, 10)    # water O21 - acyl C10

# Proton wall: the H leaving O21 must stay covalently bound to some oxygen (O21 itself,
# another water, which becomes H3O+, or an aspirin O). Without it, cv2 is satisfied by dragging the proton
# into vacuum. Same wall in every window, so it cancels in MBAR (like the water upper wall).
PROTON = CV2_BREAK[1]
ACCEPTOR_O = (6, 8, 9, 11, 21, 24, 28, 31)   # every oxygen: the wall only forbids a bare proton
PROTON_WALL = "SWITCH={RATIONAL R_0=1.3 NN=6 MM=12}"   # s(1.0 Å) ≈ 0.98, s(1.3) = 0.5, s(2.0) ≈ 0.07
PROTON_WALL_AT, PROTON_WALL_KAPPA = 0.6, 1000.0        # LOWER_WALLS on the coordination number


def natural_key(path):
    """Sort so image_2.xyz comes before image_10.xyz."""
    name = os.path.basename(path)
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def parse_args():
    p = argparse.ArgumentParser(description="Run 2D umbrella sampling windows from a directory of .xyz files.")
    p.add_argument("-i", "--input-dir", required=True,
                   help="Directory containing the .xyz files (one window per file).")
    p.add_argument("-o", "--output-dir", required=True,
                   help="Directory where all outputs (COLVAR, traj, logs) will be written.")
    p.add_argument("-k", "--kappa", type=float, required=True,
                   help="Umbrella restraint force constant on cv1 (kJ/mol/A^2).")
    p.add_argument("--kappa2", type=float, default=None,
                   help="Force constant on cv2 (kJ/mol/A^2); defaults to --kappa.")
    p.add_argument("--steps", type=int, default=10000,
                   help="MD steps per window (default: 10000 = 5 ps at 0.5 fs).")
    p.add_argument("--timestep", type=float, default=0.5,
                   help="Timestep in fs (default: 0.5).")
    p.add_argument("--start-index", type=int, default=0,
                   help="Number given to the first window in output filenames (default: 0).")
    p.add_argument("--shard", type=int, default=0, help="Run windows i with i %% nshards == shard.")
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    args = parse_args()

    xyz_files = sorted(glob.glob(os.path.join(args.input_dir, "*.xyz")), key=natural_key)
    if not xyz_files:
        raise SystemExit(f"No .xyz files found in {args.input_dir}")

    kappa1 = args.kappa
    kappa2 = args.kappa if args.kappa2 is None else args.kappa2
    total_steps = args.steps
    timestep = args.timestep

    traj_dir = os.path.join(args.output_dir, "traj_files")
    colvar_dir = os.path.join(args.output_dir, "colvar")
    log_dir = os.path.join(args.output_dir, "logs")
    for d in (traj_dir, colvar_dir, log_dir):
        os.makedirs(d, exist_ok=True)

    print(f"Found {len(xyz_files)} .xyz windows in {args.input_dir} (shard {args.shard}/{args.nshards})")
    print(f"Outputs -> {args.output_dir} | kappa = {kappa1},{kappa2} | steps = {total_steps} | dt = {timestep} fs")

    # Initialize MACE calculator (shared across all windows)
    calculator = mace_off(model="medium", device=args.device)

    plumed_pair = lambda pair: f"{pair[0] + 1},{pair[1] + 1}"

    for i, xyz_path in enumerate(xyz_files):
        if i % args.nshards != args.shard:
            continue
        win = i + args.start_index
        img = read(xyz_path)  # last frame if the file has several
        print(f"\n--- Window {win} ({i+1} of {len(xyz_files)}): {os.path.basename(xyz_path)} ---")

        # Window centers = CVs of the starting geometry
        d = img.get_distance
        cv1_val = d(*CV1_BREAK) - d(*CV1_FORM)
        cv2_val = d(*CV2_BREAK) - d(*CV2_FORM)
        print(f"cv1 = {d(*CV1_BREAK):.3f} - {d(*CV1_FORM):.3f} = {cv1_val:+.3f} | "
              f"cv2 = {d(*CV2_BREAK):.3f} - {d(*CV2_FORM):.3f} = {cv2_val:+.3f}")

        tag = f"window_{win:03d}_cv1_{cv1_val:.2f}_cv2_{cv2_val:.2f}"
        colvar_filename = os.path.join(colvar_dir, f"COLVAR_{tag}.dat")
        traj_filename = os.path.join(traj_dir, f"traj_{tag}.traj")
        plumed_log = os.path.join(log_dir, f"plumed_{tag}.log")
        md_log = os.path.join(log_dir, f"md_{tag}.log")

        # Skip windows that already finished (restart after an interruption)
        if os.path.exists(colvar_filename):
            n_done = sum(1 for line in open(colvar_filename) if not line.startswith("#"))
            if n_done >= total_steps // 10:
                print(f"Window {win} already complete, skipping")
                continue

        # Constraints
        aspirin_indices = list(range(21))
        water_o_indices = [a.index for a in img if a.symbol == "O" and a.index >= 21]
        aspirin_com = img[aspirin_indices].get_center_of_mass()

        constraints = [FixAtoms(indices=[0])]
        constraints += [Hookean(a1=o_idx, a2=aspirin_com, rt=6.5, k=2.0) for o_idx in water_o_indices]
        img.set_constraint(constraints)

        MaxwellBoltzmannDistribution(img, temperature_K=300)

        plumed_setup = [
            "UNITS LENGTH=A TIME=ps ENERGY=kj/mol",
            f"d_break: DISTANCE ATOMS={plumed_pair(CV1_BREAK)}",
            f"d_form: DISTANCE ATOMS={plumed_pair(CV1_FORM)}",
            "cv1: COMBINE ARG=d_break,d_form COEFFICIENTS=1.0,-1.0 PERIODIC=NO",
            f"d_break2: DISTANCE ATOMS={plumed_pair(CV2_BREAK)}",
            f"d_form2: DISTANCE ATOMS={plumed_pair(CV2_FORM)}",
            "cv2: COMBINE ARG=d_break2,d_form2 COEFFICIENTS=1.0,-1.0 PERIODIC=NO",
            f"restraint: RESTRAINT ARG=cv1,cv2 AT={cv1_val:.4f},{cv2_val:.4f} KAPPA={kappa1},{kappa2}",
            "com_asp: COM ATOMS=1-21",
            "d_wat: DISTANCE ATOMS=com_asp,22",
            "uwall: UPPER_WALLS ARG=d_wat AT=6.0 KAPPA=100.0",
            f"h_coord: COORDINATION GROUPA={PROTON + 1} GROUPB={','.join(str(o + 1) for o in ACCEPTOR_O)} {PROTON_WALL}",
            f"hwall: LOWER_WALLS ARG=h_coord AT={PROTON_WALL_AT} KAPPA={PROTON_WALL_KAPPA}",
            # columns: time cv1 cv2 d_break d_form d_break2 d_form2 restraint.bias h_coord hwall.bias
            "PRINT STRIDE=10 ARG=cv1,cv2,d_break,d_form,d_break2,d_form2,restraint.bias,h_coord,hwall.bias "
            f"FILE={colvar_filename}",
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
                img.calc.plumed.finalize()
            except Exception:
                pass
            if hasattr(dyn, "close"):
                dyn.close()


if __name__ == "__main__":
    main()
