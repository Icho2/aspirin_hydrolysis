export PLUMED_KERNEL=/opt/plumed/lib/libplumedKernel.so OMP_NUM_THREADS=1
for s in $(seq 0 15); do python umbrella_sampling.py -i optimized_structures/k_2000 -o windows -k 200 --steps 10000 --shard $s --nshards 16 > us_shard$s.out 2>&1 & done
wait; echo US_DONE > us_done.flag
