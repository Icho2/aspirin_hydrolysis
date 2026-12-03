"""
String method in collective variables (Maragliano, Fischer, Vanden-Eijnden & Ciccotti, JCP 125, 024106, 2006)
on (cv1, cv2), with restrained MACE-OFF + PLUMED MD at every image.

Every image of every iteration is a restrained MD run with a FIXED centre and kappa and the same PLUMED walls
as the umbrella windows (cv_restrained_geom_opt.plumed_input), written in the same COLVAR format into
windows_string/. Each one is therefore an ordinary umbrella window, and MBAR in viewer.ipynb can use it
(add Path("windows_string") to WIN_DIRS).

Per image the mean force is  dF/dz = kappa (z - <theta>), and the string update is
    z <- z - dtau M(z) dF/dz,   M_ij = sum_a (1/m_a) dtheta_i/dx_a . dtheta_j/dx_a
then the string is smoothed slightly and reparametrised to equal arc length. Endpoints move too and settle
into the basins.

Stages (each stage is a directory under string/ with centres.txt, kappa.txt, start_index.txt, seeds/):
    python string_method.py init  --n-images 32 --kappa 2000          # -> string/iter_000 (seeds from neb_drag.traj)
    python string_method.py md    --stage iter_000 --shard i --nshards n --device cuda --steps 2000
    python string_method.py update --stage iter_000                    # -> string/iter_001 (+ profile, plot)
    ... repeat md / update until the centres stop moving ...
    python string_method.py densify --stage iter_012 --spacing 0.05 --kappa 1000   # -> string/prod
    python string_method.py md --stage prod --steps 10000 ...          # dense windows for MBAR
run_string.sh does the md/update loop on a pod.

Window numbers in windows_string/: iter n uses 3000 + 100 n + image, prod uses 2000 + image.
"""
import argparse
import glob
import os
import shutil
from types import SimpleNamespace

import numpy as np

KJMOL_PER_EV = 96.48533212
ROOT_DEFAULT = "string"
WIN_DEFAULT = "windows_string"


# ---------------------------------------------------------------- CV geometry
def cv_gradients(atoms):
    """cvs and their Cartesian gradients (2, natoms, 3) for cv1 = r(6,10) - r(6,25), cv2 = r(21,23) - r(21,10)."""
    import cv_restrained_geom_opt as cro
    pos = atoms.positions
    g = np.zeros((2, len(atoms), 3))
    vals = []
    for i, (brk, frm) in enumerate([(cro.CV1_BREAK, cro.CV1_FORM), (cro.CV2_BREAK, cro.CV2_FORM)]):
        v = 0.0
        for (a, b), sgn in ((brk, +1.0), (frm, -1.0)):
            d = pos[a] - pos[b]
            r = np.linalg.norm(d)
            u = d / r
            g[i, a] += sgn * u
            g[i, b] -= sgn * u
            v += sgn * r
        vals.append(v)
    return np.array(vals), g


def metric_tensor(frames):
    """<M> over frames, in 1/amu."""
    M = np.zeros((2, 2))
    for at in frames:
        _, g = cv_gradients(at)
        w = 1.0 / at.get_masses()
        M += np.einsum("ian,jan,a->ij", g, g, w)
    return M / len(frames)


# ---------------------------------------------------------------- path helpers
def arclength(z):
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(z, axis=0).T))]


def reparametrise(z, n):
    s = arclength(z)
    t = np.linspace(0.0, s[-1], n)
    return np.c_[np.interp(t, s, z[:, 0]), np.interp(t, s, z[:, 1])]


def smooth(z, s):
    out = z.copy()
    out[1:-1] = (1 - s) * z[1:-1] + 0.5 * s * (z[:-2] + z[2:])
    return out


# ---------------------------------------------------------------- stage files
def stage_dir(root, stage):
    return os.path.join(root, stage)


def write_stage(root, stage, centres, kappa, start_index, seeds):
    d = stage_dir(root, stage)
    os.makedirs(os.path.join(d, "seeds"), exist_ok=True)
    np.savetxt(os.path.join(d, "centres.txt"), centres, fmt="%+.5f", header="cv1 cv2 (A)")
    open(os.path.join(d, "kappa.txt"), "w").write(f"{kappa}\n")
    open(os.path.join(d, "start_index.txt"), "w").write(f"{start_index}\n")
    from ase.io import write
    for k, s in enumerate(seeds):
        write(os.path.join(d, "seeds", f"image_{k:03d}.traj"), s)


def read_stage(root, stage):
    d = stage_dir(root, stage)
    centres = np.loadtxt(os.path.join(d, "centres.txt"), ndmin=2)
    kappa = float(open(os.path.join(d, "kappa.txt")).read())
    start = int(open(os.path.join(d, "start_index.txt")).read())
    return centres, kappa, start


def window_tag(win, c):
    return f"window_{win:04d}_cv1_{c[0]:.2f}_cv2_{c[1]:.2f}"


def image_files(win_dir, win, c):
    tag = window_tag(win, c)
    return (os.path.join(win_dir, "colvar", f"COLVAR_{tag}.dat"),
            os.path.join(win_dir, "traj_files", f"traj_{tag}.traj"),
            os.path.join(win_dir, "logs", f"md_{tag}.log"))


def nearest_frames(frames, centres):
    cv = np.array([cv_gradients(f)[0] for f in frames])
    return [frames[int(np.argmin(np.hypot(*(cv - c).T)))].copy() for c in centres]


# ---------------------------------------------------------------- commands
def cmd_init(a):
    from ase.io import read
    mf = np.loadtxt(a.path)
    P = mf[:, :2].copy()
    P[1:-1] = (mf[:-2, :2] + mf[1:-1, :2] + mf[2:, :2]) / 3      # same smoothing as the drag in viewer.ipynb
    z = reparametrise(P, a.n_images)
    drag = read(a.seeds_from, index=":")
    seeds = nearest_frames(drag, z)
    write_stage(a.root, "iter_000", z, a.kappa, 3000, seeds)
    print(f"iter_000: {len(z)} images, spacing {arclength(z)[-1] / (len(z) - 1):.3f} A, kappa {a.kappa}; "
          f"seeds from {a.seeds_from}")


def cmd_md(a):
    from ase import units
    from ase.calculators.plumed import Plumed
    from ase.io import read, write
    from ase.md import MDLogger
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from mace.calculators import mace_off
    import cv_restrained_geom_opt as cro

    centres, kappa, start = read_stage(a.root, a.stage)
    d = stage_dir(a.root, a.stage)
    os.makedirs(os.path.join(d, "final"), exist_ok=True)
    for sub in ("colvar", "traj_files", "logs"):
        os.makedirs(os.path.join(a.win_dir, sub), exist_ok=True)
    calc = mace_off(model="medium", device=a.device)
    opt_args = SimpleNamespace(kappa=5000.0, fmax=0.05, max_steps=1000)

    for k in range(a.shard, len(centres), a.nshards):
        c = centres[k]
        win = start + k
        colvar, traj, mdlog = image_files(a.win_dir, win, c)
        final = os.path.join(d, "final", f"image_{k:03d}.traj")
        if os.path.exists(final) and os.path.exists(colvar):
            print(f"image {k}: done, skipping"); continue
        for f in (colvar, traj):                      # never append to a partial run
            if os.path.exists(f):
                os.remove(f)

        atoms = read(os.path.join(d, "seeds", f"image_{k:03d}.traj"))
        cro.set_constraints(atoms)
        x = cv_gradients(atoms)[0]
        if np.hypot(*(x - c)) > a.reseed_tol:          # far from the centre: restrained opt onto it first
            n = int(np.ceil(np.hypot(*(c - x)) / 0.1))
            for f in np.linspace(0, 1, n + 1)[1:]:
                t = x + f * (c - x)
                cro.restrained_opt(atoms, calc, t[0], t[1], opt_args, os.devnull, None, os.devnull)
        if atoms.get_momenta() is None or not np.any(atoms.get_momenta()):
            MaxwellBoltzmannDistribution(atoms, temperature_K=300)

        atoms.calc = Plumed(calc=calc, input=cro.plumed_input(c[0], c[1], kappa, colvar),
                            timestep=a.timestep * units.fs, kT=300 * units.kB, atoms=atoms,
                            log=colvar.replace(".dat", ".plumed.log"))
        dyn = Langevin(atoms, timestep=a.timestep * units.fs, temperature_K=300,
                       friction=0.01 / units.fs, trajectory=traj, loginterval=10)
        dyn.attach(MDLogger(dyn, atoms, mdlog, header=True, stress=False, peratom=False), interval=10)
        try:
            dyn.run(a.steps)
        finally:
            atoms.calc.plumed.finalize()
            if hasattr(dyn, "close"):
                dyn.close()
        atoms.calc = None
        write(final, atoms)                            # positions + momenta: next iteration continues from here
        print(f"image {k} ({c[0]:+.3f}, {c[1]:+.3f}) window {win}: {a.steps} steps", flush=True)


def image_stats(a, centres, start, k):
    """<theta> (after discard) and <M> of image k."""
    from ase.io import read
    colvar, traj, _ = image_files(a.win_dir, start + k, centres[k])
    if not os.path.exists(colvar):
        raise SystemExit(f"missing {colvar}: run md for this stage first")
    data = np.loadtxt(colvar, comments="#", ndmin=2)[a.discard:]
    frames = read(traj, index=f"{a.discard}::5")
    return data[:, 1:3].mean(axis=0), metric_tensor(frames)


def cmd_update(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ase.io import read

    centres, kappa, start = read_stage(a.root, a.stage)
    n_it = int(a.stage.split("_")[1])
    stats = [image_stats(a, centres, start, k) for k in range(len(centres))]
    mean = np.array([m for m, _ in stats])
    M = np.array([m for _, m in stats])
    kappa_ev = kappa / KJMOL_PER_EV
    grad = kappa_ev * (centres - mean)                 # dF/dz, eV/A

    # Free-energy profile along this string (thermodynamic integration of the mean force)
    dz = np.diff(centres, axis=0)
    F = np.r_[0.0, np.cumsum(0.5 * np.einsum("ki,ki->k", grad[1:] + grad[:-1], dz))]
    s = arclength(centres)
    slide = np.hypot(*(mean - centres).T)
    np.savetxt(os.path.join(stage_dir(a.root, a.stage), "profile.txt"),
               np.c_[s, centres, mean, grad, F, slide], fmt="%+.5f",
               header="s cv1 cv2 mean_cv1 mean_cv2 dFdcv1 dFdcv2 (eV/A) F_eV slide_A")

    # String update with the metric; M is scaled by its average trace so alpha is dimensionless
    Mn = M / np.mean(np.trace(M, axis1=1, axis2=2) / 2)
    step = a.alpha * np.einsum("kij,kj->ki", Mn, mean - centres)
    norm = np.hypot(*step.T)
    step *= np.minimum(1.0, a.max_step / np.maximum(norm, 1e-12))[:, None]
    z = reparametrise(smooth(centres + step, a.smooth), len(centres))
    move = np.hypot(*(z - centres).T)

    # Seeds for the next iteration: the final frame of the nearest image of this iteration
    d = stage_dir(a.root, a.stage)
    finals = [read(os.path.join(d, "final", f"image_{k:03d}.traj")) for k in range(len(centres))]
    seeds = [finals[int(np.argmin(np.hypot(*(centres - c).T)))] for c in z]
    nxt = f"iter_{n_it + 1:03d}"
    write_stage(a.root, nxt, z, kappa, 3000 + 100 * (n_it + 1), seeds)

    i_ts = int(np.argmax(F))
    print(f"{a.stage}: F max {F[i_ts]:.3f} eV ({F[i_ts] * KJMOL_PER_EV:.0f} kJ/mol) at "
          f"({centres[i_ts, 0]:+.2f}, {centres[i_ts, 1]:+.2f}); dF(end - start) {F[-1]:+.3f} eV")
    print(f"  largest slide <theta> - z: {slide.max():.3f} A (image {int(np.argmax(slide))})")
    print(f"  string moved: max {move.max():.4f} A, rms {np.sqrt(np.mean(move ** 2)):.4f} A  -> {nxt}")

    # Plot: all strings so far + this profile
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5))
    for st in sorted(glob.glob(os.path.join(a.root, "iter_*", "centres.txt"))):
        c = np.loadtxt(st, ndmin=2)
        last = os.path.dirname(st).endswith(nxt)
        ax0.plot(*c.T, "-o" if last else "-", ms=3, lw=1.5 if last else 0.6,
                 color="C3" if last else "0.6", label=nxt if last else None)
    ax0.plot(*mean.T, "x", color="C0", ms=4, label=f"<theta> {a.stage}")
    ax0.set_xlabel("cv1 (A)"); ax0.set_ylabel("cv2 (A)"); ax0.legend(fontsize=8); ax0.grid(alpha=0.3)
    ax1.plot(s, F, "o-", ms=3)
    ax1.set_xlabel("arc length along string (A)"); ax1.set_ylabel("F (eV), mean-force integral")
    ax1.set_title(a.stage); ax1.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(a.root, f"{a.stage}.png"), dpi=150); plt.close()


def cmd_densify(a):
    from ase.io import read
    centres, _, _ = read_stage(a.root, a.stage)
    n = int(np.ceil(arclength(centres)[-1] / a.spacing)) + 1
    z = reparametrise(centres, n)
    if a.offset > 0:                                    # parallel lines either side of the string
        t = np.gradient(z, axis=0); t /= np.hypot(*t.T)[:, None]
        nrm = np.c_[-t[:, 1], t[:, 0]]
        z = np.vstack([z, z + a.offset * nrm, z - a.offset * nrm])
    d = stage_dir(a.root, a.stage)
    pool = [read(f) for f in sorted(glob.glob(os.path.join(d, "final", "image_*.traj")))] \
        or [read(f) for f in sorted(glob.glob(os.path.join(d, "seeds", "image_*.traj")))]
    seeds = nearest_frames(pool, z)
    if os.path.exists(stage_dir(a.root, "prod")):
        raise SystemExit(f"{stage_dir(a.root, 'prod')} exists; remove it first")
    write_stage(a.root, "prod", z, a.kappa, 2000, seeds)
    print(f"prod: {len(z)} windows from {a.stage} (spacing {a.spacing} A, offset {a.offset} A), kappa {a.kappa}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=ROOT_DEFAULT, help="string state directory")
    p.add_argument("--win-dir", default=WIN_DEFAULT, help="umbrella-format output (COLVAR/traj) for MBAR")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init")
    s.add_argument("--path", default="mfep_path.txt")
    s.add_argument("--seeds-from", default="neb_drag.traj")
    s.add_argument("--n-images", type=int, default=32)
    s.add_argument("--kappa", type=float, default=2000.0, help="kJ/mol/A^2 on each CV")

    s = sub.add_parser("md")
    s.add_argument("--stage", required=True)
    s.add_argument("--steps", type=int, default=2000, help="0.5 fs steps per image (2000 = 1 ps)")
    s.add_argument("--timestep", type=float, default=0.5)
    s.add_argument("--reseed-tol", type=float, default=0.1, help="A; restrained opt first if the seed is further")
    s.add_argument("--device", default="cuda")
    s.add_argument("--shard", type=int, default=0)
    s.add_argument("--nshards", type=int, default=1)

    s = sub.add_parser("update")
    s.add_argument("--stage", required=True)
    s.add_argument("--discard", type=int, default=40, help="COLVAR rows dropped as equilibration (10 steps each)")
    s.add_argument("--alpha", type=float, default=0.5, help="fraction of the way towards <theta> per iteration")
    s.add_argument("--max-step", type=float, default=0.05, help="A, cap on an image's move per iteration")
    s.add_argument("--smooth", type=float, default=0.1)

    s = sub.add_parser("densify")
    s.add_argument("--stage", required=True, help="converged iteration whose string to fill")
    s.add_argument("--spacing", type=float, default=0.05)
    s.add_argument("--offset", type=float, default=0.0, help="A; also add lines this far either side")
    s.add_argument("--kappa", type=float, default=1000.0)

    a = p.parse_args()
    {"init": cmd_init, "md": cmd_md, "update": cmd_update, "densify": cmd_densify}[a.cmd](a)


if __name__ == "__main__":
    main()
