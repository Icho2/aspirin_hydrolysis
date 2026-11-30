#!/bin/bash
# Round 3 (pod): sample the cv2 ≈ -0.85 band where the O21-C10 bond snaps shut.
#   1) restrained optimisation (kappa 5000, proton wall) at every point in gap_targets_r3.txt
#   2) umbrella windows, kappa 1000 on cv1 and 5000 on cv2 (stiff enough to hold the bond mid-formation)
export PLUMED_KERNEL=/opt/plumed/lib/libplumedKernel.so OMP_NUM_THREADS=1
cd "$(dirname "$0")"
NSH=16

for s in $(seq 0 $((NSH - 1))); do
  python cv_restrained_geom_opt.py --device cuda --kappa 5000 --targets gap_targets_r3.txt \
    --out-dir optimized_structures/k_5000_r3 --shard $s --nshards $NSH > opt_r3_shard$s.out 2>&1 &
done
wait
echo OPT_DONE > opt_r3_done.flag

for s in $(seq 0 $((NSH - 1))); do
  python -u umbrella_sampling.py -i optimized_structures/k_5000_r3 -o windows_r3 -k 1000 --kappa2 5000 \
    --steps 10000 --start-index 500 --shard $s --nshards $NSH > us_r3_shard$s.out 2>&1 &
done
wait
echo US_DONE > us_r3_done.flag
