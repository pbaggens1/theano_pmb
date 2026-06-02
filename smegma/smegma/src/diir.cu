#include <iostream>
#include <math.h>
#include "magma_internal.h"
#include <cuda.h>
#include "smegma_vars.h"


#define DTYPE double
#define DPTR magmaDouble_ptr 

/* Assume that r comes in dimensioned  (P+1)*bs
   Packs the varoance rho into the 0-th AR parameter
*/
#define PMAX 150
__global__
void iir(DTYPE *a, DTYPE*x, int p, int N) {
   DTYPE *ap, *xp;
   int isamp;
   isamp = threadIdx.x;
   ap = &a[isamp*(p+1)];
   xp = &x[isamp*N];
   DTYPE sum, stdv;
   int i,idx;

   stdv = sqrt(ap[0]);
   for(i=0; i<N; ++i) {
	xp[i]*=stdv;
	sum=0;
	if(i>=p){
           for(idx=1; idx<=p; ++idx) sum -= xp[i-idx] * ap[idx];
	} else {
           for(idx=1; idx<=i; ++idx) sum -= xp[i-idx] * ap[idx];
	}
	xp[i]+=sum;
   }
}

extern "C" magma_int_t
magma_diir_gpu_shared(
    magma_int_t p, magma_int_t N, DPTR da, DPTR dx, magma_int_t nbatch,  
    magma_int_t *info,  magma_mode_t mode)
{

    /* Local variables */
    DTYPE *dx_cuda, *da_cuda;
    int x_size= nbatch*N*sizeof(DTYPE);
    int a_size= nbatch*(p+1)*sizeof(DTYPE);
    *info = 0;
    if (*info != 0) {
        return *info;
    }
    
    cudaMallocManaged(&dx_cuda, x_size);
    cudaMallocManaged(&da_cuda, a_size);
    cudaMemcpy(dx_cuda , dx, x_size, cudaMemcpyHostToDevice);
    cudaMemcpy(da_cuda , da, a_size, cudaMemcpyHostToDevice);
    
    iir <<<1, (nbatch)>>>(da_cuda, dx_cuda, p, N);

    cudaDeviceSynchronize();
    cudaMemcpy(dx, dx_cuda , x_size, cudaMemcpyDeviceToHost);
    cudaFree(dx_cuda);
    cudaFree(da_cuda);
    
    *info = 0;
    return *info;
} 

extern "C" magma_int_t
smegma_diir( magma_int_t p, magma_int_t N, DPTR da,  DPTR dx, magma_int_t nbatch,  magma_int_t *info)
{
    magma_mode_t mode = MagmaHybrid;
    magma_diir_gpu_shared(  p, N, da, dx, nbatch,  info,  mode);
    return *info;
}


