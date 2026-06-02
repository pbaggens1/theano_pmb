#include <iostream>
#include <math.h>
#include "magma_internal.h"
#include <cuda.h>
#include "smegma_vars.h"


// C = dot(A,B)
// where:
// A is nb,nA,mA
// B is nb,nB,mB
// C is nb,nA,mB
__global__
void sbatched_dot(float *A, float *B, float *C, int nA, int mA, int nB, int mB, int *fail)  {
    int i,j,k;
    float s, *Ap, *Bp, *Cp;
    int ibatch;

    ibatch = threadIdx.x;
    Ap = &A[ibatch*nA*mA];
    Bp = &B[ibatch*nB*mB];
    Cp = &C[ibatch*nA*mB];

    for(i=0; i<nA; ++i)  {
        for(j=0; j<mB; ++j)  {
           for(s=k=0; k<mA; ++k)  s += Ap[i*mA+k]* Bp[k*mB+j];
           Cp[i*mB+j]=s;
        }
    }
}
        
extern "C" magma_int_t
magma_sbatched_dot_LL_expert_gpu_shared(
   magma_int_t nA, magma_int_t mA,
   magma_int_t nB, magma_int_t mB,
    magmaFloat_ptr dA, 
    magmaFloat_ptr dB, 
    magmaFloat_ptr dC, 
    int nbatch,  
    magma_int_t *info,  magma_mode_t mode)
{

    /* Local variables */
    float *dA_cuda, *dB_cuda, *dC_cuda;
    int fail=0, A_size= nbatch*nA*mA*sizeof(float), B_size= nbatch*nB*mB*sizeof(float), C_size= nbatch*nA*mB*sizeof(float);
    int ncore = nbatch;

    *info = 0;
    
    cudaMallocManaged(&dA_cuda, A_size);
    cudaMallocManaged(&dB_cuda, B_size);
    cudaMallocManaged(&dC_cuda, C_size);
    cudaMemcpy(dA_cuda , dA, A_size, cudaMemcpyHostToDevice);
    cudaMemcpy(dB_cuda , dB, B_size, cudaMemcpyHostToDevice);
    
    sbatched_dot<<<1, ncore>>>(dA_cuda, dB_cuda, dC_cuda, nA, mA, nB, mB, &fail);

    cudaDeviceSynchronize();
    cudaMemcpy(dC, dC_cuda , C_size, cudaMemcpyDeviceToHost);
    cudaFree(dA_cuda);
    cudaFree(dB_cuda);
    cudaFree(dC_cuda);
    
    *info = fail;
    return *info;
} 

extern "C" magma_int_t
smegma_sbatched_dot(  magma_int_t nA,  magma_int_t mA, magma_int_t nB,  magma_int_t mB, 
    magmaFloat_ptr dA,  magmaFloat_ptr dB,   magmaFloat_ptr dC, int nbatch,  magma_int_t *info)
{
    magma_mode_t mode = MagmaHybrid;
    magma_sbatched_dot_LL_expert_gpu_shared(nA, mA, nB, mB, dA, dB, dC, nbatch, info, mode);
    return *info;
}


