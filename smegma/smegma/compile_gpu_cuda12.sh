NVCC_OPTS=" --ptxas-options=-v -m64 -O3  -DNDEBUG -DMAGMA_NOAFFINITY -DBATCH_DISABLE_CHECKING  -DMIN_CUDA_ARCH=300 -I/usr/local/cuda/include -I../magma-2.5.2/control -I../magma-2.5.2/include -I./include -DADD_ "

#  -maxrregcount=64
# -use_fast_math
# for MAGMA
#g++ -m64 -O3 -fPIC -fopenmp -DNDEBUG -DADD_ -Wall -Wshadow -DMAGMA_NOAFFINITY -DBATCH_DISABLE_CHECKING -pedantic -Wno-long-long 
# -std=c++11 -DHAVE_CUBLAS -DMIN_CUDA_ARCH=300 -I/usr/local/cuda/include $INCLUDES -c -o src/spotrf_gpu.o src/spotrf_gpu.cpp


/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS -c -o src/drel_attn.o --shared src/drel_attn.cu
/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS -c -o src/srel_attn.o --shared src/srel_attn.cu
/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS -c -o src/drel_attn_lop.o --shared src/drel_attn_lop.cu
/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS -c -o src/srel_attn_lop.o --shared src/srel_attn_lop.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/dtggen.o --shared src/dtggen.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/sar2rc.o --shared src/sar2rc.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/dar2rc.o --shared src/dar2rc.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/stoep_solv.o --shared src/stoep_solv.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/dtoep_solv.o --shared src/dtoep_solv.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/dlevinson.o --shared src/dlevinson.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/slevinson.o --shared src/slevinson.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/diir.o --shared src/diir.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/siir.o --shared src/siir.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/spotrf_gpu_batch.o --shared src/spotrf_gpu_batch.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/dpotrf_gpu_batch.o --shared src/dpotrf_gpu_batch.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/schol_solv.o --shared src/schol_solv.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/dchol_solv.o --shared src/dchol_solv.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/dbatched_dot.o --shared src/dbatched_dot.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/sbatched_dot.o --shared src/sbatched_dot.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/stri_solv.o --shared src/stri_solv.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/dtri_solv.o --shared src/dtri_solv.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/dinv_nl.o --shared src/dinv_nl.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/sinv_nl.o --shared src/sinv_nl.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/ssp_exp.o --shared src/ssp_exp.cu
#/usr/local/cuda/bin/nvcc  --compiler-options '-fPIC -m64 -O3' $NVCC_OPTS  -c -o src/dsp_exp.o --shared src/dsp_exp.cu

# for CUDA
#/usr/local/cuda-11.8/bin/nvcc --ptxas-options=-v --compiler-options '-fPIC -m64 -O3 -std=c++11' -m64 -O3  -DNDEBUG -DADD_ -DMAGMA_NOAFFINITY -DBATCH_DISABLE_CHECKING -DHAVE_CUBLAS -DMIN_CUDA_ARCH=300 -I/usr/local/cuda/include $INCLUDES -c -o src/spotrf_gpu_batch.o --shared src/spotrf_gpu_batch.cu
g++ -m64     -fPIC -fopenmp -shared -o lib/libsmegma.so src/dar2rc.o src/dchol_solv.o src/diir.o src/dlevinson.o \
	src/dtoep_solv.o src/dtri_solv.o src/sar2rc.o src/schol_solv.o src/siir.o src/slevinson.o src/spotrf_gpu_batch.o \
       src/sbatched_dot.o src/dbatched_dot.o  src/dtggen.o  src/stggen.o src/dinv_nl.o  src/sinv_nl.o src/srel_attn.o src/drel_attn.o\
       src/srel_attn_lop.o src/drel_attn_lop.o \
	 src/dpotrf_gpu_batch.o src/stoep_solv.o src/stri_solv.o src/ssp_exp.o src/dsp_exp.o -L/usr/local/cuda/lib -lstdc++ -lm \
   -L/usr/local/cuda/targets/x86_64-linux/lib -lcublas -lcusparse -lcudart -lcudadevrt -lcusolver


#
#	-L./lib -L/usr/local/cuda/lib -lblas_fix  -lstdc++ -lm -lcublas -lcusparse -lcudart -lcudadevrt
# -L./lib -L/usr/local/cuda/lib -lblas_fix -framework Accelerate -lstdc++ -lm -lcublas -lcusparse -lcudart -lcudadevrt
#sudo cp lib/libmagma.so  /home/paul.baggenstoss/miniconda3/lib/libmagma.so
#sudo cp include/magma_s.h include/magma_d.h /home/paul.baggenstoss/miniconda3/include/
