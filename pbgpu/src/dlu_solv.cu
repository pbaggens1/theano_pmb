#include <iostream>
#include <math.h>
#include "magma_internal.h"
#include <cuda.h>
#include "pbgpu_vars.h"

#define MAX(a,b) ( (a)>(b) ? (a) : (b))

#define USE_CUSOLVER 0

#if USE_CUSOLVER 
#include  <cuda_runtime.h>
#include <cusolverDn.h>
#endif

#define DTYPE double

//Solves A*x=b for x using a=LU(A) and pivits indx and stores in place x--> b

__device__
void lubksb(DTYPE *a, int n, DTYPE *indx, DTYPE *b) {

    int i,ii= -1,ip,j;
    DTYPE sum;

    for (i=0;i<n;i++) {
        ip=(int) indx[i];
        sum=b[ip];
        b[ip]=b[i];
        if (ii > -1)
            for (j=ii;j<=(i-1);j++) sum -= a[i*n+j]*b[j];
        else if (sum) ii=i;
        b[i]=sum;
    }
    for (i=(n-1);i>=0;i--) {
        sum=b[i];
        for (j=i+1;j<n;j++) sum -= a[i*n+j]*b[j];
        b[i]=sum/a[i*n+i];
    }
}

#define C_IDX(i,j) ((i)*n+(j))
__global__
void lu_solv(DTYPE *y, DTYPE *B,   DTYPE *dpiv, int N, int nbatch, int complx, int *fail)  {
    DTYPE  *yp, *Bp, *piv;
    int isamp;

    isamp = threadIdx.x;
    printf("Core %d\n",isamp);
    Bp = &B[isamp*N*N];
    yp = &y[isamp*N];
    piv = &dpiv[isamp*N];
    lubksb(Bp, N, piv, yp);
}
        
extern "C" magma_int_t
pbgpu_dlu_solv_(
    magmaDouble_ptr dy, 
    magmaDouble_ptr dB, 
    magmaDouble_ptr dpiv, 
    magmaDouble_ptr dx, 
    magma_int_t N, 
    int nbatch,  
    int complx,  
    magma_int_t *info)
{

    /* Local variables */
    DTYPE  *dB_cuda, *dpiv_cuda, *dx_cuda; 
    int fail=0, array_size= nbatch*N*N*sizeof(DTYPE), psize= nbatch*N*sizeof(DTYPE);
    int ncore = nbatch;
    cudaError_t err;

    *info = 0;
    cudaMallocManaged(&dB_cuda, array_size);
    cudaMallocManaged(&dpiv_cuda, psize);
    cudaMallocManaged(&dx_cuda, psize);

    // is done 'in place' so input y overwrites output x
    cudaMemcpy(dx_cuda , dy, psize, cudaMemcpyHostToDevice);
    cudaMemcpy(dB_cuda , dB, array_size, cudaMemcpyHostToDevice);
    cudaMemcpy(dpiv_cuda , dpiv, psize, cudaMemcpyHostToDevice);
    //printf("Complex %d , N=%d, nbatch=%d\n",complx, N, nbatch);
    //printf("Launching %d cores\n",ncore);
    
    lu_solv<<<1, ncore>>>(dx_cuda, dB_cuda, dpiv_cuda, N,  nbatch, complx ,  &fail);

    cudaDeviceSynchronize();

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("dlu_solv(4): CUDA error: %s\n", cudaGetErrorString(err));
    }

    cudaMemcpy(dx, dx_cuda , psize, cudaMemcpyDeviceToHost);
    cudaFree(dB_cuda);
    cudaFree(dpiv_cuda);
    cudaFree(dx_cuda);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("dlu_solv(5): CUDA error: %s\n", cudaGetErrorString(err));
    }
    
    *info = fail;
    return *info;
} 

/***************************************************************************//**
    magma_chol_solv_LL_expert_gpu_shared with mode = MagmaHybrid.
    Computation is hybrid, part on CPU (panels), part on GPU (matrix updates).
    @see magma_chol_solv_LL_expert_gpu_shared
    @ingroup magma_potrf
*******************************************************************************/
extern "C" magma_int_t
pbgpu_dlu_solv( magmaDouble_ptr dy, magmaDouble_ptr dB, magmaDouble_ptr dpiv, magmaDouble_ptr dx, magma_int_t N, int nbatch,  int complx, magma_int_t *info)
{
    pbgpu_dlu_solv_(dy, dB, dpiv, dx, N, nbatch, complx, info);
    return *info;
}

