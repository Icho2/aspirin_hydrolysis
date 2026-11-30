#!/bin/bash
# Round 2 (pod): fill the gaps left by round 1, with the proton wall on.
#   1) restrained optimisation (kappa 5000, proton wall) at every point in gap_targets.txt
#   2) umbrella windows (kappa 1000 on both CVs) seeded from those structures
# Round-1 windows that stranded H23 are excluded in the analysis (windows/excluded_windows.txt).
export PLUMED_KERNEL=/opt/plumed/lib/libplumedKernel.so OMP_NUM_THREADS=1
cd "$(dirname "$0")"
NSH=16

for s in $(seq 0 $((NSH - 1))); do
  python cv_restrained_geom_opt.py --device cuda --kappa 5000 --targets gap_targets.txt \
    --out-dir optimized_structures/k_5000_gaps --shard $s --nshards $NSH > opt_gaps_shard$s.out 2>&1 &
done
wait
echo OPT_DONE > opt_done.flag

for s in $(seq 0 $((NSH - 1))); do
  python -u umbrella_sampling.py -i optimized_structures/k_5000_gaps -o windows_gaps -k 1000 \
    --steps 10000 --start-index 300 --shard $s --nshards $NSH > us_gaps_shard$s.out 2>&1 &
done
wait
echo US_DONE > us_done.flag
