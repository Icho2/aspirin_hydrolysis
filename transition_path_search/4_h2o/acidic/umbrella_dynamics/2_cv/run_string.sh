#!/bin/bash
# String method loop (pod). Usage: ./run_string.sh FIRST_ITER LAST_ITER [STEPS]
#   needs string/iter_FIRST (python string_method.py init ... creates iter_000)
#   each iteration: md on NP shards in parallel, then update -> next iteration
export PLUMED_KERNEL=${PLUMED_KERNEL:-/opt/plumed/lib/libplumedKernel.so} OMP_NUM_THREADS=1
cd "$(dirname "$0")"
FIRST=$1; LAST=$2; STEPS=${3:-2000}
NP=${NPROC_USE:-16}
mkdir -p string/logs
for n in $(seq $FIRST $LAST); do
  st=$(printf "iter_%03d" $n)
  for s in $(seq 0 $((NP - 1))); do
    python -u string_method.py md --stage $st --steps $STEPS --device cuda --shard $s --nshards $NP \
      > string/logs/md_${st}_shard$s.out 2>&1 &
  done
  wait
  python -u string_method.py update --stage $st 2>&1 | tee -a string/convergence.log
done
echo STRING_DONE > string/done.flag
