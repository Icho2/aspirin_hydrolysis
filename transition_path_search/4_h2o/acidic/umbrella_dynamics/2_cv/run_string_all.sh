#!/bin/bash
# Full string-method job (pod): init -> iterate until converged (or MAX_IT) -> densify -> dense windows.
# Usage: nohup ./run_string_all.sh > string_all.log 2>&1 &
# Progress: string/convergence.log ; finished when string/ALL_DONE exists.
export PLUMED_KERNEL=${PLUMED_KERNEL:-/opt/mm/envs/us/lib/libplumedKernel.so} OMP_NUM_THREADS=1
cd "$(dirname "$0")"
NP=${NPROC_USE:-32}           # one process per image
MAX_IT=${MAX_IT:-15}
STEPS=${STEPS:-2000}          # per image per iteration (1 ps)
CONV=${CONV:-0.01}            # A; converged when max image move < CONV twice in a row
PROD_STEPS=${PROD_STEPS:-10000}
mkdir -p string/logs

[ -d string/iter_000 ] || python -u string_method.py init --n-images 32 --kappa 2000

calm=0; n=0
while [ $n -lt $MAX_IT ]; do
  st=$(printf "iter_%03d" $n)
  for s in $(seq 0 $((NP - 1))); do
    python -u string_method.py md --stage $st --steps $STEPS --device cuda --shard $s --nshards $NP \
      > string/logs/md_${st}_shard$s.out 2>&1 &
  done
  wait
  out=$(python -u string_method.py update --stage $st 2>&1 | grep -v -i warn)
  echo "$out" | tee -a string/convergence.log
  mv=$(echo "$out" | sed -n 's/.*string moved: max \([0-9.]*\) A.*/\1/p')
  n=$((n + 1))
  if [ -n "$mv" ] && python -c "import sys; sys.exit(0 if $mv < $CONV else 1)"; then calm=$((calm + 1)); else calm=0; fi
  [ $calm -ge 2 ] && { echo "converged after $n iterations" | tee -a string/convergence.log; break; }
done
last=$(printf "iter_%03d" $n)
echo "densify from $last" | tee -a string/convergence.log

[ -d string/prod ] || python -u string_method.py densify --stage $last --spacing 0.05 --kappa 1000
for s in $(seq 0 $((NP - 1))); do
  python -u string_method.py md --stage prod --steps $PROD_STEPS --device cuda --shard $s --nshards $NP \
    > string/logs/md_prod_shard$s.out 2>&1 &
done
wait
echo "prod done $(date -u)" | tee -a string/convergence.log
touch string/ALL_DONE
