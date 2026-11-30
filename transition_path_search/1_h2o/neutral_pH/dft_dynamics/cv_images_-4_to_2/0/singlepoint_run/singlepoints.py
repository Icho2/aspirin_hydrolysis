"""
r2SCAN-D4/vDZP/CPCM(water) single points with GPU4PySCF for every image in an extxyz file.

Usage: python singlepoints.py all_images.xyz vdzp.nw results/  [--first N]

Writes one JSON per image to results/ (restartable: finished images are skipped).
"""
import argparse, json, os, sys, time, traceback
import numpy as np
from ase.io import read
from pyscf import gto
from pyscf.gto.basis import parse_nwchem, parse_nwchem_ecp
from gpu4pyscf import dft

HARTREE_TO_EV = 27.211386245988
EPS_WATER = 78.3553


def build_mol(atoms, basis_file, charge=0, spin=0):
    with open(basis_file) as fh:
        txt = fh.read()
    # Split the BSE NWChem export into its orbital-basis and ECP sections
    i_ecp = txt.find("\nECP")
    basis_txt = txt if i_ecp < 0 else txt[:i_ecp]
    ecp_txt = "" if i_ecp < 0 else txt[i_ecp:]
    elems = sorted(set(atoms.get_chemical_symbols()))
    basis = {e: parse_nwchem.parse(basis_txt, symb=e) for e in elems}
    ecp = {}
    for e in elems:
        if f"\n{e} nelec" in ecp_txt:
            ecp[e] = parse_nwchem_ecp.parse(ecp_txt, symb=e)
    mol = gto.M(
        atom=[(s, p) for s, p in zip(atoms.get_chemical_symbols(), atoms.positions)],
        unit="Angstrom", basis=basis, ecp=ecp, charge=charge, spin=spin,
        cart=False, verbose=0,
    )
    return mol


def run_one(atoms, basis_file):
    mol = build_mol(atoms, basis_file)
    mf = dft.RKS(mol, xc="r2scan")
    mf.disp = "d4"
    mf.grids.level = 3
    mf.conv_tol = 1e-9
    mf.max_cycle = 200
    mf = mf.PCM()
    mf.with_solvent.method = "C-PCM"
    mf.with_solvent.eps = EPS_WATER
    t0 = time.time()
    e = mf.kernel()
    dt = time.time() - t0
    e_disp = None
    try:
        e_disp = float(mf.scf_summary.get("dispersion"))
    except Exception:
        pass
    return dict(energy_hartree=float(e), energy_ev=float(e) * HARTREE_TO_EV,
                converged=bool(mf.converged), dispersion_hartree=e_disp,
                nao=int(mol.nao), nelectron=int(mol.nelectron), wall_s=dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images"); ap.add_argument("basis"); ap.add_argument("outdir")
    ap.add_argument("--first", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    images = read(a.images, ":")
    if a.first:
        images = images[: a.first]
    print(f"{len(images)} images", flush=True)
    for i, at in enumerate(images):
        out = os.path.join(a.outdir, f"image_{i:03d}.json")
        if os.path.exists(out):
            continue
        try:
            r = run_one(at, a.basis)
        except Exception as exc:
            r = dict(error=repr(exc), traceback=traceback.format_exc())
        r.update(image=i, cv=float(at.info.get("cv", np.nan)))
        with open(out, "w") as fh:
            json.dump(r, fh)
        if "error" in r:
            print(f"[{i:03d}] ERROR {r['error']}", flush=True)
        else:
            print(f"[{i:03d}] cv={r['cv']:.3f} E={r['energy_hartree']:.8f} Ha "
                  f"conv={r['converged']} nao={r['nao']} {r['wall_s']:.1f}s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
