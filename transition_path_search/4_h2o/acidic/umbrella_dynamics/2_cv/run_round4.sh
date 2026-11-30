#!/bin/bash
# Round 4 (pod): two line scans, run side by side.
#   Set A: cv1 held at 0.93 (kappa 5000), cv2 scanned -2.8..-1.2 every 0.1 (kappa 1000)
#   Set B: cv2 held at -0.92 (kappa 5000), cv1 scanned 1.0..1.8 every 0.05 (kappa 1000)
# Seeds: restrained optimisation at kappa 5000 with the proton wall, one process per target.
export PLUMED_KERNEL=/opt/plumed/lib/libplumedKernel.so OMP_NUM_THREADS=1
cd "$(dirname "$0")"

for f in targets_r4a/t*.txt; do
  python cv_restrained_geom_opt.py --device cuda --kappa 5000 --targets $f \
    --out-dir optimized_structures/k_5000_r4a/$(basename $f .txt) > opt_r4a_$(basename $f .txt).out 2>&1 &
done
NB=17
for s in $(seq 0 $((NB - 1))); do
  python cv_restrained_geom_opt.py --device cuda --kappa 5000 --targets targets_r4b.txt \
    --out-dir optimized_structures/k_5000_r4b --shard $s --nshards $NB > opt_r4b_shard$s.out 2>&1 &
done
wait
cp optimized_structures/k_5000_r4a/t*/*.xyz optimized_structures/k_5000_r4a/   # one flat folder of seeds for umbrella_sampling.py
echo OPT_DONE > opt_r4_done.flag

for s in $(seq 0 16); do
  python -u umbrella_sampling.py -i optimized_structures/k_5000_r4a -o windows_r4a -k 5000 --kappa2 1000 \
    --steps 10000 --start-index 600 --shard $s --nshards 17 > us_r4a_shard$s.out 2>&1 &
  python -u umbrella_sampling.py -i optimized_structures/k_5000_r4b -o windows_r4b -k 1000 --kappa2 5000 \
    --steps 10000 --start-index 700 --shard $s --nshards 17 > us_r4b_shard$s.out 2>&1 &
done
wait
echo US_DONE > us_r4_done.flag
