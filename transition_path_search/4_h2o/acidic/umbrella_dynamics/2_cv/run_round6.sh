#!/bin/bash
# Round 6 (pod). Usage: ./run_round6.sh SET K1 K2 START_INDEX
#   SET = r6a | r6b1 | r6b2 ; targets in targets_$SET/ (one file per point)
#   seeds: restrained opt at kappa 5000 with the proton wall, NP processes at a time
#   windows: umbrella_sampling.py, kappa K1 on cv1, K2 on cv2, NP shards
SET=$1; K1=$2; K2=$3; START=$4
export PLUMED_KERNEL=/opt/plumed/lib/libplumedKernel.so OMP_NUM_THREADS=1
cd "$(dirname "$0")"
NP=${NPROC_USE:-24}

ls targets_$SET/t*.txt | xargs -P $NP -I{} sh -c 't=$(basename {} .txt); python cv_restrained_geom_opt.py --device cuda --kappa 5000 --targets {} --out-dir optimized_structures/k_5000_$0/$t > opt_$0_$t.out 2>&1' $SET
mkdir -p optimized_structures/k_5000_$SET/flat
cp optimized_structures/k_5000_$SET/t*/*.xyz optimized_structures/k_5000_$SET/flat/
echo OPT_DONE > opt_${SET}_done.flag

for s in $(seq 0 $((NP - 1))); do
  python -u umbrella_sampling.py -i optimized_structures/k_5000_$SET/flat -o windows_$SET -k $K1 --kappa2 $K2 \
    --steps 10000 --start-index $START --shard $s --nshards $NP > us_${SET}_shard$s.out 2>&1 &
done
wait
echo US_DONE > us_${SET}_done.flag
