#include <iostream>
#include <math.h>
#include "magma_internal.h"
#include <cuda.h>
#include "smegma_vars.h"

#define MAX(a,b) ( (a)>(b) ? (a) : (b))

#define USE_CUSOLVER 0

#if USE_CUSOLVER 
#include  <cuda_runtime.h>
#include <cusolverDn.h>
#endif

#define DTYPE double


/***************************************************************************//**
    Purpose
    -------
    SPOTRF computes the Cholesky factorization of a real symmetric
    positive definite matrix dA and solves db = dA * c for c  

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
    db      REAL array on the GPU, dimension (nbatch,N)
    dA      REAL array on the GPU, dimension (nbatch,N,N)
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

/* This program solves 
   A * x = b   for x, where A is symmetric PD
               A gets set to cholesky decomp C
               b gets over-written with x
               c is the intermediate  x solution t
                    c = C\b
*/

#define C_IDX(i,j) ((i)*n+(j))
// CUDA Kernel function to add the elements of two arrays on the GPU
__global__
void chol_lower(DTYPE *A, DTYPE *b, DTYPE *c, int n, int m, int jobs_per_core, int nbatch, int *fail)  {
    int i,j,k;
    DTYPE x,r,ldet=0, *Ap, *bp, *cp;
    int ijob, jobnr, isamp, iblock;

    // ijob is the job counter on this core
    for(ijob=0; ijob<jobs_per_core; ++ijob) {
        // jobnr  job counter on all cores
        jobnr = threadIdx.x*jobs_per_core + ijob;
        if (jobnr < m*nbatch) {
            // isamp is the sample within m
            isamp = jobnr % m;
            iblock = (jobnr-isamp) / m;
            Ap = &A[iblock*n*n];
            bp = &b[iblock*n*m + isamp*n];
            cp = &c[iblock*n*m + isamp*n];

            /* Compute the Cholesky Decomposition -> Ap  */
            for(j=0; j<n; ++j) {
               x = Ap[C_IDX(j,j)];
               for(k=0; k<j; ++k)  x -= Ap[C_IDX(j,k)]*Ap[C_IDX(j,k)];
               if(x<0) {
                  *fail=1;
                  return;
               }
               ldet += log(x);
               x = sqrt(x);
               Ap[C_IDX(j,j)]=x;
               r=1.0/x;
               for(i= j+1; i < n; i++) {
                  x= Ap[C_IDX(i,j)];
                  for(k = 0; k < j; k++) x -=  Ap[C_IDX(i,k)]*Ap[C_IDX(j,k)];
                  Ap[C_IDX(i,j)] = x * r; 
               }
            }
            /* zero the upper triangle */
            for(j=0; j<n; ++j) {
               for(i= 0; i < j; i++) {
                  Ap[C_IDX(i,j)] = 0;
               }
            }
            
            /* solve for intermediate column vector solution (2.53) */
            bp[0]=bp[0]/Ap[0];
            cp[0]=bp[0];
            for (k=1; k<n; ++k) {
                for (j=0; j<k; ++j) bp[k] -= bp[j]*Ap[C_IDX(k,j)];
                bp[k] /= Ap[C_IDX(k,k)];
                cp[k]=bp[k];
            }
            /* solve for final column vector solution */
            for(k=n-1; k>=0; --k) {
                for(j=k+1; j<n; ++j) {
                    bp[k] -= bp[j] * Ap[C_IDX(j,k)];
                }
                bp[k] /= Ap[C_IDX(k,k)];
            }
           return;
        }
    }
}
        
extern "C" magma_int_t
magma_dchol_solv_LL_expert_gpu_shared(
    magma_uplo_t uplo, magma_int_t n, magma_int_t m,
    magmaDouble_ptr dA, 
    magmaDouble_ptr db, 
    magmaDouble_ptr dc, 
    int nbatch,  
    magma_int_t *info,  magma_mode_t mode)
{

    /* Local variables */
    DTYPE *dA_cuda, *db_cuda, *dc_cuda;
    int fail=0, array_size= nbatch*n*n*sizeof(DTYPE), bsize= nbatch*n*m*sizeof(DTYPE);
    int jobs_per_core = MAX(1,nbatch * m / NCORE);
    int ncore = nbatch * m / jobs_per_core + 1;


    *info = 0;
    if (uplo != MagmaUpper && uplo != MagmaLower) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } 
    if (*info != 0) {
        return *info;
    }
    
    cudaMallocManaged(&dA_cuda, array_size);
    cudaMallocManaged(&db_cuda, bsize);
    cudaMallocManaged(&dc_cuda, bsize);
    cudaMemcpy(dA_cuda , dA, array_size, cudaMemcpyHostToDevice);
    cudaMemcpy(db_cuda , db, bsize, cudaMemcpyHostToDevice);
    
#if USE_CUSOLVER 
    cusolverDnHandle_t handle;
    cublasFillMode_t ul;
    cusolverStatus_t cs;
    int Lwork;
    DTYPE *ap, *bp;
    DTYPE * Work_cuda, *dw;
    int cu_info, i;

    if (uplo == MagmaUpper) {
      ul=CUBLAS_FILL_MODE_UPPER;
    } else {
      ul=CUBLAS_FILL_MODE_LOWER;
    }
    cusolverDnCreate(&handle);
    cs = cusolverDnDpotrf_bufferSize(handle, ul, n, dA_cuda, n, &Lwork);
    cudaMallocManaged(&Work_cuda, Lwork*nbatch*sizeof(DTYPE));

    for(i=0; i<nbatch; ++i) {
          ap = &dA_cuda[i*n*n];
          dw = &Work_cuda[i*Lwork];
          cs = cusolverDnDpotrf(handle, ul, n, ap, n, dw, Lwork , &cu_info);
    }
    cudaDeviceSynchronize();
    for(i=0; i<nbatch; ++i) {
          ap = &dA_cuda[i*n*n];
          bp = &db_cuda[i*n*m];
          dw = &Work_cuda[i*Lwork];
          cs = cusolverDnDpotrs(handle, ul, n, m, ap, n, bp, n, &cu_info);
    }
    cudaDeviceSynchronize();
    cudaFree(Work_cuda);

#else
    if (uplo == MagmaUpper) {
     chol_lower<<<1, ncore>>>(dA_cuda, db_cuda, dc_cuda, n, m, jobs_per_core, nbatch, &fail);
    }
    else {
     chol_lower<<<1, ncore>>>(dA_cuda, db_cuda, dc_cuda, n, m, jobs_per_core, nbatch, &fail);
    }
    cudaDeviceSynchronize();
#endif
    cudaMemcpy(dA, dA_cuda , array_size, cudaMemcpyDeviceToHost);
    cudaMemcpy(db, db_cuda , bsize, cudaMemcpyDeviceToHost);
    cudaMemcpy(dc, dc_cuda , bsize, cudaMemcpyDeviceToHost);
    cudaFree(dA_cuda);
    cudaFree(db_cuda);
    cudaFree(dc_cuda);
    
    *info = fail;
    return *info;
} /* magma_chol_solv_LL_expert_gpu_shared */

/***************************************************************************//**
    magma_chol_solv_LL_expert_gpu_shared with mode = MagmaHybrid.
    Computation is hybrid, part on CPU (panels), part on GPU (matrix updates).
    @see magma_chol_solv_LL_expert_gpu_shared
    @ingroup magma_potrf
*******************************************************************************/
extern "C" magma_int_t
smegma_dchol_solv( magma_uplo_t uplo, magma_int_t n,  magma_int_t m, 
    magmaDouble_ptr dA,  magmaDouble_ptr db,   magmaDouble_ptr dc, int nbatch,  magma_int_t *info)
{
    magma_mode_t mode = MagmaHybrid;
    magma_dchol_solv_LL_expert_gpu_shared(uplo, n, m, dA, db, dc, nbatch, info, mode);
    return *info;
}


