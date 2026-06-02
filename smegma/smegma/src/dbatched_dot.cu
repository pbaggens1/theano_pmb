#include <iostream>
#include <math.h>
#include "magma_internal.h"
#include <cuda.h>
#include "smegma_vars.h"

#define USE_CUBLAS 1

#if !USE_CUBLAS

// C = dot(A,B)
// where:
// A is nb,nA,mA
// B is nb,nB,mB
// C is nb,nA,mB
__global__
void dbatched_dot(double *A, double *B, double *C, int nA, int mA, int nB, int mB, int *fail)  {
    int i,j,k;
    double s, *Ap, *Bp, *Cp;
    int ibatch;

    ibatch = threadIdx.x;
    Ap = &A[ibatch*nA*mA];
    Bp = &B[ibatch*nB*mB];
    Cp = &C[ibatch*nA*mB];

    for(i=0; i<nA; ++i)  {
        for(j=0; j<mB; ++j)  {
           for(s=k=0; k<mA; ++k) {
                s += Ap[i*mA+k]* Bp[k*mB+j];
           }
           Cp[i*mB+j]=s;
           //Cp[i*mB+j] = magma_ddot(mA, &Ap[i*mA], 1, &Bp[j], mB, queue); 
        }
    }
}
#endif
        
extern "C" magma_int_t
magma_dbatched_dot_LL_expert_gpu_shared(
   magma_int_t nA, magma_int_t mA,
   magma_int_t nB, magma_int_t mB,
    magmaDouble_ptr dA, 
    magmaDouble_ptr dB, 
    magmaDouble_ptr dC, 
    int nbatch,  
    magma_int_t *info,  magma_mode_t mode)
{

    /* Local variables */
    double *dA_cuda, *dB_cuda, *dC_cuda;
    int fail=0, A_size= nbatch*nA*mA*sizeof(double), B_size= nbatch*nB*mB*sizeof(double), C_size= nbatch*nA*mB*sizeof(double);

    *info = 0;
    
    cudaMallocManaged(&dA_cuda, A_size);
    cudaMallocManaged(&dB_cuda, B_size);
    cudaMallocManaged(&dC_cuda, C_size);
    cudaMemcpy(dA_cuda , dA, A_size, cudaMemcpyHostToDevice);
    cudaMemcpy(dB_cuda , dB, B_size, cudaMemcpyHostToDevice);
    
#if USE_CUBLAS
   cublasHandle_t handle;
   cublasCreate(&handle);
   // A is nA X mA
   // B is nB X mB
   
   double alpha = 1.0;  double beta = 1.0;
   cublasDgemmStridedBatched(handle,
                              CUBLAS_OP_N, // transA 
                              CUBLAS_OP_N, // transB
                              nA, mB, mA,
                              &alpha, (const double*)dA_cuda, mA, nA*mA,
                              (const double*)dB_cuda, mB, nB*mB, &beta,
                              dC_cuda, mB, nA*mB, nbatch);
#else
    dbatched_dot<<<1, nbatch>>>(dA_cuda, dB_cuda, dC_cuda, nA, mA, nB, mB, &fail);
    cudaDeviceSynchronize();
#endif
    cudaMemcpy(dC, dC_cuda , C_size, cudaMemcpyDeviceToHost);
#if USE_CUBLAS
    cublasDestroy(handle);
#endif
    cudaFree(dA_cuda);
    cudaFree(dB_cuda);
    cudaFree(dC_cuda);

    
    *info = fail;
    return *info;
} 

extern "C" magma_int_t
smegma_dbatched_dot(  magma_int_t nA,  magma_int_t mA, magma_int_t nB,  magma_int_t mB, 
    magmaDouble_ptr dA,  magmaDouble_ptr dB,   magmaDouble_ptr dC, int nbatch,  magma_int_t *info)
{
    magma_mode_t mode = MagmaHybrid;
    magma_dbatched_dot_LL_expert_gpu_shared(nA, mA, nB, mB, dA, dB, dC, nbatch, info, mode);
    return *info;
}


