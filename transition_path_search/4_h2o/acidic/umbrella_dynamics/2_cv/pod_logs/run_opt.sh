export PLUMED_KERNEL=/opt/plumed/lib/libplumedKernel.so OMP_NUM_THREADS=1
for s in $(seq 0 12); do python cv_restrained_geom_opt.py --device cuda --shard $s --nshards 13 > opt_shard$s.out 2>&1 & done
wait; echo OPT_DONE > opt_done.flag
