
/*
    -- MAGMA (version 2.5.2) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date November 2019

       @author Stan Tomov
       @author Mark Gates
       @author Azzam Haidar
       @author Ahmad Abdelfattah
       
       @generated from src/zpotrf_gpu.cpp, normal z -> s, Sun Nov 24 14:37:18 2019
*/
#include <iostream>
#include <math.h>
#include "magma_internal.h"
#include <cuda.h>
#include "smegma_vars.h"

#define USE_CUSOLVER 1

#if USE_CUSOLVER 
#include  <cuda_runtime.h>
#include <cusolverDn.h>
#endif



/***************************************************************************//**
    Purpose
    -------
    SPOTRF computes the Cholesky factorization of a real symmetric
    positive definite matrix dA.

    The factorization has the form
        dA = U**H * U,   if UPLO = MagmaUpper, or
        dA = L  * L**H,  if UPLO = MagmaLower,
    where U is an upper triangular matrix and L is lower triangular.

    This is the block version of the algorithm, calling Level 3 BLAS.

    Arguments
    ---------
    @param[in]
    uplo    magma_uplo_t
      -     = MagmaUpper:  Upper triangle of dA is stored;
      -     = MagmaLower:  Lower triangle of dA is stored.

    @param[in]
    n       INTEGER
            The order of the matrix dA.  N >= 0.

    @param[in,out]
    dA      REAL array on the GPU, dimension (LDDA,N)
            On entry, the symmetric matrix dA.  If UPLO = MagmaUpper, the leading
            N-by-N upper triangular part of dA contains the upper
            triangular part of the matrix dA, and the strictly lower
            triangular part of dA is not referenced.  If UPLO = MagmaLower, the
            leading N-by-N lower triangular part of dA contains the lower
            triangular part of the matrix dA, and the strictly upper
            triangular part of dA is not referenced.
    \n
            On exit, if INFO = 0, the factor U or L from the Cholesky
            factorization dA = U**H * U or dA = L * L**H.

    @param[in]
    ldda     INTEGER
            The leading dimension of the array dA.  LDDA >= max(1,N).
            To benefit from coalescent memory accesses LDDA must be
            divisible by 16.

    @param[out]
    info    INTEGER
      -     = 0:  successful exit
      -     < 0:  if INFO = -i, the i-th argument had an illegal value
      -     > 0:  if INFO = i, the leading minor of order i is not
                  positive definite, and the factorization could not be
                  completed.

    @param[in]
    mode    magma_mode_t
      -     = MagmaNative:  Factorize dA using GPU only mode (only uplo=MagmaLower is available);
      -     = MagmaHybrid:  Factorize dA using Hybrid (CPU/GPU) mode.

    @ingroup magma_potrf
*******************************************************************************/


#define C_IDX(i,j) ((i)*n+(j))
// CUDA Kernel function to add the elements of two arrays on the GPU
__global__
void chol_upper(float *A, int n, int *fail)  {
    int i,j,k;
    float x,r,ldet=0;
    float *work1;
    
    /* Compute the Cholesky Decomposition -> work1  */
    work1 = &A[threadIdx.x*n*n];
    for(j=0; j<n; ++j) {
       x = work1[C_IDX(j,j)];
       for(k=0; k<j; ++k)  x -= work1[C_IDX(j,k)]*work1[C_IDX(j,k)];
       if(x<0) {
          *fail=1;
          return;
       }
       ldet += log(x);
       x = sqrt(x);
       work1[C_IDX(j,j)]=x;
       r=1.0/x;
       for(i= j+1; i < n; i++) {
          x= work1[C_IDX(i,j)];
          for(k = 0; k < j; k++) x -=  work1[C_IDX(i,k)]*work1[C_IDX(j,k)];
          work1[C_IDX(i,j)] = x * r; 
       }
    }
    /* zero the upper triangle */
    for(j=0; j<n; ++j) {
       for(i= 0; i < j; i++) {
          work1[C_IDX(i,j)] = 0;
       }
    }
   return;
}
__global__
void chol_lower(float *A, int n, int *fail)  {
    int i,j,k;
    float x,r,ldet=0;
    float *work1;
    
    /* Compute the Cholesky Decomposition -> work1  */
    work1 = &A[threadIdx.x*n*n];
    for(j=0; j<n; ++j) {
       x = work1[C_IDX(j,j)];
       for(k=0; k<j; ++k)  x -= work1[C_IDX(k,j)]*work1[C_IDX(k,j)];
       if(x<0) {
          *fail=1;
          return;
       }
       ldet += log(x);
       x = sqrt(x);
       work1[C_IDX(j,j)]=x;
       r=1.0/x;
       for(i= j+1; i < n; i++) {
          x= work1[C_IDX(j,i)];
          for(k = 0; k < j; k++) x -=  work1[C_IDX(k,i)]*work1[C_IDX(k,j)];
          work1[C_IDX(j,i)] = x * r; 
       }
    }
    /* zero the lower triangle */
    for(j=0; j<n; ++j) {
       for(i= 0; i < j; i++) {
          work1[C_IDX(j,i)] = 0;
       }
    }
   return;
}

extern "C" magma_int_t
magma_spotrf_LL_expert_gpu_shared(
    magma_uplo_t uplo, magma_int_t n,
    magmaFloat_ptr dA, magma_int_t ldda, magma_int_t  nbatch,
    magma_int_t *info, magma_mode_t mode)
{


    /* Local variables */
    float *dA_cuda;
    int fail=0, array_size= nbatch*n*n*sizeof(float);

    *info = 0;
    if (uplo != MagmaUpper && uplo != MagmaLower) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (ldda < max(1,n)) {
        *info = -4;
    }
    if (*info != 0) {
        return *info;
    }
    
    
    cudaMallocManaged(&dA_cuda, array_size);
    cudaMemcpy(dA_cuda , dA, array_size, cudaMemcpyHostToDevice);

#if USE_CUSOLVER 
    //cusolverDnHandle_t handle,
    //cublasFillMode_t uplo,
    //int n,
    //double *A,
    //int lda,
    //int *Lwork );
//cusolverStatus_t
//cusolverDnSpotrf_bufferSize(cusolverDnHandle_t handle,
//                 cublasFillMode_t uplo,
//                 int n,
//                 float *A,
//                 int lda,
//                 int *Lwork );

    int potrf_bufferSize = n*n;
    float * Work_cuda;
    int cu_info;
    cudaMallocManaged(&Work_cuda, potrf_bufferSize*nbatch*sizeof(float));

   cusolverDnHandle_t handle;
   int stat,i;
   float *ap,*wp;
   cudaError  cudaStatus;
   //     # set whether upper or lower part of matrix A stored
   cublasFillMode_t ul;

   if (uplo == MagmaUpper) {
     ul=CUBLAS_FILL_MODE_UPPER;
   } else {
     ul=CUBLAS_FILL_MODE_LOWER;
   }
   cusolverDnCreate(&handle);

   // Create a stream for every operation
   //   cudaStream_t *streams = (cudaStream_t *) malloc(nbatch*sizeof(cudaStream_t));
   //  for(i=0; i<nbatch; i++) cudaStreamCreate(&streams[i]);
   // supposedly cublas routines are non-blocking and will run
   // concurrently if possible, so no streams are needed
/*cusolverStatus_t
cusolverDnSpotrf(cusolverDnHandle_t handle,
           cublasFillMode_t uplo,
           int n,
           float *A,
           int lda,
           float *Workspace,
           int Lwork,
           int *devInfo );
*/

   for(i=0; i< nbatch; ++i) {
      // Set CUDA stream
      //cublasSetStream(handle, streams[i]);
      ap=&dA_cuda[i*n*n];
      wp=&Work_cuda[i*potrf_bufferSize];
      stat = cusolverDnSpotrf(handle, ul, n, ap, n, wp,potrf_bufferSize,&cu_info);
   }
   cudaStatus = cudaDeviceSynchronize ();
   //free(streams);

#else
    
    if (uplo == MagmaUpper) {
        //=========================================================
        /* Compute the Cholesky factorization A = U'*U. */
     chol_upper<<<1, nbatch>>>(dA_cuda, n, &fail);
    }
    else {
        //=========================================================
        // Compute the Cholesky factorization A = L*L'.
     chol_lower<<<1, nbatch>>>(dA_cuda, n, &fail);
    }
#endif
    cudaDeviceSynchronize();
    cudaMemcpy(dA, dA_cuda , array_size, cudaMemcpyDeviceToHost);

    cudaFree(dA_cuda);
    *info = fail;
    return *info;
} /* magma_spotrf_LL_expert_gpu_shared */

/***************************************************************************//**
    magma_spotrf_LL_expert_gpu_shared with mode = MagmaHybrid.
    Computation is hybrid, part on CPU (panels), part on GPU (matrix updates).
    @see magma_spotrf_LL_expert_gpu_shared
    @ingroup magma_potrf
*******************************************************************************/
extern "C" magma_int_t
smegma_spotrf_gpu_batch(
    magma_uplo_t uplo, magma_int_t n,
    magmaFloat_ptr dA, magma_int_t ldda,
    int nbatch, magma_int_t *info )
{
    magma_mode_t mode = MagmaHybrid;
    magma_spotrf_LL_expert_gpu_shared(uplo, n, dA, ldda, nbatch, info, mode);
    return *info;
}

