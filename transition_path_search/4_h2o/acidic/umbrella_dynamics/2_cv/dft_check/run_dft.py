"""wB97M-D3(BJ)/def2-TZVPPD energies + forces (charge +1, singlet) with GPU4PySCF. Resumes from results/."""
import os, sys, time
import numpy as np
from pyscf import gto
from gpu4pyscf.dft import rks

d = np.load("frames.npz")
sym, X = list(d["symbols"]), d["positions"]
os.makedirs("results", exist_ok=True)
HA, BOHR = 27.211386245988, 0.529177210903
n = int(sys.argv[1]) if len(sys.argv) > 1 else len(X)
for k in range(n):
    out = f"results/{k:04d}.npz"
    if os.path.exists(out): continue
    t = time.time()
    mol = gto.M(atom=list(zip(sym, X[k])), basis="def2-tzvppd", charge=1, spin=0, verbose=0)
    mf = rks.RKS(mol, xc="wb97m-d3bj").density_fit()
    mf.grids.level = 3; mf.conv_tol = 1e-8; mf.max_cycle = 100
    e = float(mf.kernel())
    if not mf.converged:
        print(k, "NOT CONVERGED", flush=True); continue
    g = mf.nuc_grad_method().kernel()
    g = np.asarray(g.get() if hasattr(g, "get") else g)
    disp = float(mf.scf_summary.get("dispersion", np.nan))
    np.savez(out + ".tmp.npz", E=e * HA, F=-g * HA / BOHR, disp=disp * HA)
    os.replace(out + ".tmp.npz", out)
    print(k, f"E={e:.6f} Ha disp={disp:.5f} nao={mol.nao} t={time.time()-t:.1f}s", flush=True)
print("DFT_DONE", flush=True)
