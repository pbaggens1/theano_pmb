gcc -fPIC -m64 -O3 -c -o src/tggen.o --shared src/tggen.c
g++ -m64     -fPIC -fopenmp -shared -o lib/libsmegma.so src/dar2rc.o src/dchol_solv.o src/diir.o src/dlevinson.o \
	src/dtoep_solv.o src/dtri_solv.o src/sar2rc.o src/schol_solv.o src/siir.o src/slevinson.o src/spotrf_gpu_batch.o \
       src/sbatched_dot.o src/dbatched_dot.o  \
	 src/dpotrf_gpu_batch.o src/stoep_solv.o src/stri_solv.o -L/usr/local/cuda/lib -lstdc++ -lm \
   -L/usr/local/cuda-10.2/targets/x86_64-linux/lib -lcublas -lcusparse -lcudart -lcudadevrt -lcusolver

#
#	-L./lib -L/usr/local/cuda/lib -lblas_fix  -lstdc++ -lm -lcublas -lcusparse -lcudart -lcudadevrt
# -L./lib -L/usr/local/cuda/lib -lblas_fix -framework Accelerate -lstdc++ -lm -lcublas -lcusparse -lcudart -lcudadevrt
#sudo cp lib/libmagma.so  /home/paul.baggenstoss/miniconda3/lib/libmagma.so
#sudo cp include/magma_s.h include/magma_d.h /home/paul.baggenstoss/miniconda3/include/
