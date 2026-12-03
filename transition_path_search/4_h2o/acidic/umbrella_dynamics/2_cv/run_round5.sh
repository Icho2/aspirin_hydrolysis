#!/bin/bash
# Round 5 (pod): line scan with cv1 held at 2.0 (kappa 5000), cv2 scanned -1.0..0.5 every 0.1 (kappa 1000).
# Seeds: restrained optimisation at kappa 5000 with the proton wall, one process per target.
export PLUMED_KERNEL=/opt/plumed/lib/libplumedKernel.so OMP_NUM_THREADS=1
cd "$(dirname "$0")"

for f in targets_r5/t*.txt; do
  t=$(basename $f .txt)
  python cv_restrained_geom_opt.py --device cuda --kappa 5000 --targets $f \
    --out-dir optimized_structures/k_5000_r5/$t > opt_r5_$t.out 2>&1 &
done
wait
cp optimized_structures/k_5000_r5/t*/*.xyz optimized_structures/k_5000_r5/   # flat folder of seeds for umbrella_sampling.py
echo OPT_DONE > opt_r5_done.flag

NS=16
for s in $(seq 0 $((NS - 1))); do
  python -u umbrella_sampling.py -i optimized_structures/k_5000_r5 -o windows_r5 -k 5000 --kappa2 1000 \
    --steps 10000 --start-index 800 --shard $s --nshards $NS > us_r5_shard$s.out 2>&1 &
done
wait
echo US_DONE > us_r5_done.flag
