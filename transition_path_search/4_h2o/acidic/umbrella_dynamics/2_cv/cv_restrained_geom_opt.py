"""
2D CV-restrained geometry optimisation (MACE-OFF + PLUMED) to seed umbrella windows.

CVs (0-based ASE indices; PLUMED is 1-based):
    cv1 = r(6,10)  - r(6,25)    ester C10-O6 breaks, O6 takes H25 from hydronium
    cv2 = r(21,23) - r(21,10)   water O21-H23 breaks, O21-C10 bond forms
    plus a wall keeping H23 bonded to some oxygen (no bare proton)

For every cv1 value on the grid (a "column") the structure is first walked from the
input geometry to (cv1, cv2_min) in small steps, then cv2 is scanned upward, each
optimisation starting from the previous converged geometry. Columns are independent,
so they can be split across processes with --shard/--nshards.
With --targets FILE an arbitrary list of (cv1, cv2) points is used instead of the grid.

Usage:
    python cv_restrained_geom_opt.py --device cuda --shard 0 --nshards 8
"""
import argparse
import os

import numpy as np
from ase import units
from ase.calculators.plumed import Plumed
from ase.constraints import FixAtoms, Hookean
from ase.io import read, write
from ase.optimize import BFGS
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

MAX_RAMP_STEP = 0.25   # Å, largest jump in either CV between successive optimisations


def cvs_of(atoms):
    d = atoms.get_distance
    return (d(*CV1_BREAK) - d(*CV1_FORM), d(*CV2_BREAK) - d(*CV2_FORM))


def plumed_input(c1, c2, kappa, colvar_file):
    p = lambda pair: f"{pair[0] + 1},{pair[1] + 1}"
    return [
        "UNITS LENGTH=A TIME=ps ENERGY=kj/mol",
        f"d_break: DISTANCE ATOMS={p(CV1_BREAK)}",
        f"d_form: DISTANCE ATOMS={p(CV1_FORM)}",
        "cv1: COMBINE ARG=d_break,d_form COEFFICIENTS=1.0,-1.0 PERIODIC=NO",
        f"d_break2: DISTANCE ATOMS={p(CV2_BREAK)}",
        f"d_form2: DISTANCE ATOMS={p(CV2_FORM)}",
        "cv2: COMBINE ARG=d_break2,d_form2 COEFFICIENTS=1.0,-1.0 PERIODIC=NO",
        f"restraint: RESTRAINT ARG=cv1,cv2 AT={c1:.4f},{c2:.4f} KAPPA={kappa},{kappa}",
        "com_asp: COM ATOMS=1-21",
        "d_wat: DISTANCE ATOMS=com_asp,22",
        "uwall: UPPER_WALLS ARG=d_wat AT=6.0 KAPPA=100.0",
        f"h_coord: COORDINATION GROUPA={PROTON + 1} GROUPB={','.join(str(o + 1) for o in ACCEPTOR_O)} {PROTON_WALL}",
        f"hwall: LOWER_WALLS ARG=h_coord AT={PROTON_WALL_AT} KAPPA={PROTON_WALL_KAPPA}",
        "PRINT STRIDE=10 ARG=cv1,cv2,d_break,d_form,d_break2,d_form2,restraint.bias,h_coord,hwall.bias "
        f"FILE={colvar_file}",
    ]


def set_constraints(atoms):
    aspirin_com = atoms[list(range(21))].get_center_of_mass()
    water_o = [a.index for a in atoms if a.symbol == "O" and a.index >= 21]
    cons = [FixAtoms(indices=[0])]
    cons += [Hookean(a1=o, a2=aspirin_com, rt=6.5, k=2.0) for o in water_o]
    atoms.set_constraint(cons)


def restrained_opt(atoms, calculator, c1, c2, args, colvar_file, traj_file, log_file):
    plumed_log = os.devnull if colvar_file == os.devnull else colvar_file.replace(".dat", ".plumed.log")
    atoms.calc = Plumed(calc=calculator, input=plumed_input(c1, c2, args.kappa, colvar_file),
                        timestep=0.5 * units.fs, kT=300 * units.kB, atoms=atoms, log=plumed_log)
    try:
        opt = BFGS(atoms, trajectory=traj_file, logfile=log_file)
        converged = opt.run(fmax=args.fmax, steps=args.max_steps)
    finally:
        atoms.calc.plumed.finalize()  # flush COLVAR/log
    atoms.calc = None
    return converged


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--xyz", default="aspirin_h2o_acidic_4_waters.xyz")
    p.add_argument("--out-dir", default="optimized_structures/k_200")
    p.add_argument("--kappa", type=float, default=200.0, help="kJ/mol/Å² on each CV")
    p.add_argument("--cv1", type=float, nargs=3, default=[-1.5, 1.5, 0.25], metavar=("START", "STOP", "STEP"))
    p.add_argument("--cv2", type=float, nargs=3, default=[-2.75, 1.0, 0.25], metavar=("START", "STOP", "STEP"))
    p.add_argument("--targets", default=None,
                   help="Text file of 'cv1 cv2' targets to use instead of the --cv1/--cv2 grid "
                        "(e.g. gap-filling points); grouped into cv1 columns and scanned upward in cv2.")
    p.add_argument("--fmax", type=float, default=0.01)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    return p.parse_args()


def grid(start, stop, step):
    return np.round(np.arange(start, stop + 0.5 * step, step), 3)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    calculator = mace_off(model="medium", device=args.device)

    if args.targets:
        t = np.round(np.loadtxt(args.targets, ndmin=2)[:, :2], 3)
        plan = {c1: sorted(t[t[:, 0] == c1, 1].tolist()) for c1 in np.unique(t[:, 0])}
    else:
        cv2_grid = grid(*args.cv2).tolist()
        plan = {c1: cv2_grid for c1 in grid(*args.cv1)}
    columns = sorted(plan)[args.shard::args.nshards]
    print(f"{sum(len(v) for v in plan.values())} targets in {len(plan)} cv1 columns")
    print(f"shard {args.shard}/{args.nshards}: columns {[float(c) for c in columns]}", flush=True)

    summary = open(os.path.join(args.out_dir, f"summary_shard{args.shard}.txt"), "w")
    summary.write("# target_cv1 target_cv2 cv1 cv2 converged file\n")

    for c1 in columns:
        atoms = read(args.xyz)
        set_constraints(atoms)
        opt_log = os.path.join(args.out_dir, f"opt_cv1_{c1:+.2f}.log")

        for c2 in plan[c1]:
            # Walk from the current geometry to (c1, c2) in steps of at most MAX_RAMP_STEP
            # (from the input geometry for the first target, between targets afterwards)
            x0, y0 = cvs_of(atoms)
            n_ramp = int(np.ceil(max(abs(c1 - x0), abs(c2 - y0)) / MAX_RAMP_STEP))
            for f in np.linspace(0, 1, n_ramp + 1)[1:-1]:
                restrained_opt(atoms, calculator, x0 + f * (c1 - x0), y0 + f * (c2 - y0),
                               args, os.devnull, None, opt_log)

            tag = f"cv1_{c1:+.2f}_cv2_{c2:+.2f}_k_{args.kappa:g}"
            base = os.path.join(args.out_dir, tag)
            ok = restrained_opt(atoms, calculator, c1, c2, args, base + ".dat", base + ".traj", opt_log)
            write(base + ".xyz", atoms)
            x, y = cvs_of(atoms)
            summary.write(f"{c1:+.3f} {c2:+.3f} {x:+.4f} {y:+.4f} {int(ok)} {tag}.xyz\n")
            summary.flush()
            print(f"{tag}: cv1={x:+.3f} cv2={y:+.3f} converged={ok}", flush=True)
    summary.close()


if __name__ == "__main__":
    main()
