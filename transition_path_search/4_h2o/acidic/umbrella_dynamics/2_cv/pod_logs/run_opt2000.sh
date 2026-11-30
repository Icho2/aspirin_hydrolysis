export PLUMED_KERNEL=/opt/plumed/lib/libplumedKernel.so OMP_NUM_THREADS=1
for s in $(seq 0 12); do python cv_restrained_geom_opt.py --device cuda --shard $s --nshards 13 --kappa 2000 --out-dir optimized_structures/k_2000 > opt2000_shard$s.out 2>&1 & done
wait; echo OPT_DONE > opt_done.flag
