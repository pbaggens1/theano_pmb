#include <iostream>
#include <math.h>
#include "magma_internal.h"
#include <cuda.h>
#include "smegma_vars.h"

#define USE_CUBLAS 0

#define MAX(a,b) ( (a)>(b) ? (a) : (b))

#define DTYPE double
#define DPTR magmaDouble_ptr 

#if USE_CUBLAS 
#include  <cuda_runtime.h>
#include <cusolverDn.h>
#else

#define C_IDX(i,j) ((i)*n+(j))
// CUDA Kernel function to add the elements of two arrays on the GPU
__global__
void dtrisolv_lower(DTYPE *A, DTYPE *b, int n, int m, int jobs_per_core, int nbatch, int *fail)  {
    int j,k;
    DTYPE *Ap, *bp;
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
    
            for(k=n-1; k>=0; --k) {
                for(j=k+1; j<n; ++j) bp[k] -= bp[j] * Ap[C_IDX(k,j)];
                bp[k] /= Ap[C_IDX(k,k)];
            }
       }
   }

   return;
}

__global__
void dtrisolv_lower_t(DTYPE *A, DTYPE *b, int n, int m, int jobs_per_core, int nbatch, int *fail)  {
    int j,k;
    DTYPE *Ap, *bp;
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
    
            for(k=n-1; k>=0; --k) {
                for(j=k+1; j<n; ++j) bp[k] -= bp[j] * Ap[C_IDX(j,k)];
                bp[k] /= Ap[C_IDX(k,k)];
            }
        }
    }

   return;
}

__global__
void dtrisolv_upper(DTYPE *A, DTYPE *b, int n, int m, int jobs_per_core, int nbatch, int *fail)  {
    // each batch solves m samples for a matrix A 
    int j,k;
    DTYPE  *Ap, *bp;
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
            /* solve for intermediate column vector solution (2.53) */
            for (k=0; k<n; ++k) {
                for (j=0; j<k; ++j) bp[k] -= bp[j]*Ap[C_IDX(k,j)];
                bp[k] /= Ap[C_IDX(k,k)];
            }
       }
   }

   return;
}

__global__
void dtrisolv_upper_t(DTYPE *A, DTYPE *b, int n, int m, int jobs_per_core, int nbatch, int *fail)  {
    int j,k;
    DTYPE  *Ap, *bp;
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
            /* solve for intermediate column vector solution (2.53) */
            for (k=0; k<n; ++k) {
                for (j=0; j<k; ++j) bp[k] -= bp[j]*Ap[C_IDX(j,k)];
                bp[k] /= Ap[C_IDX(k,k)];
            }
        }
    }
   return;
}
#endif

extern "C" magma_int_t
magma_dtri_solv_LL_expert_gpu_shared(
    magma_uplo_t uplo, magma_int_t trans, magma_int_t n, magma_int_t m,
    DPTR dA, 
    DPTR db, 
    magma_int_t nbatch,  
    magma_int_t *info,  magma_mode_t mode)
{

    /* Local variables */
    DTYPE *dA_cuda, *db_cuda;
    int fail=0, asize= nbatch*n*n*sizeof(DTYPE), bsize= nbatch*n*m*sizeof(DTYPE);

    *info = 0;
    if (uplo != MagmaUpper && uplo != MagmaLower) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } 
    if (*info != 0) {
        return *info;
    }
    
    cudaMallocManaged(&dA_cuda, asize);
    cudaMallocManaged(&db_cuda, bsize);
    cudaMemcpy(dA_cuda , dA, asize, cudaMemcpyHostToDevice);
    cudaMemcpy(db_cuda , db, bsize, cudaMemcpyHostToDevice);
    
#if USE_CUBLAS 

   cublasHandle_t handle;
   int stat,i;
   double *ap,*bp;
   cudaError  cudaStatus;
   double alpha=1.0;
   //     # indicates matrix A is on left of B
   cublasSideMode_t side=CUBLAS_SIDE_LEFT;
   //     # set whether upper or lower part of matrix A stored
   cublasFillMode_t ul;
   //     # indicates elements on diagonal of matrix A may not be unity
   cublasDiagType_t diag=CUBLAS_DIAG_NON_UNIT;
   cublasOperation_t trn;

   if (uplo == MagmaUpper) {
     ul=CUBLAS_FILL_MODE_UPPER;
   } else {
     ul=CUBLAS_FILL_MODE_LOWER;
   } 
    // handle Fortran vs C ordering by flipping meaning of trans
   if (!trans) {
      trn =CUBLAS_OP_T;
   } else {
      trn =CUBLAS_OP_N;
   }
   cublasCreate(&handle);

   // Create a stream for every DGEMM operation
   //   cudaStream_t *streams = (cudaStream_t *) malloc(nbatch*sizeof(cudaStream_t));
   //  for(i=0; i<nbatch; i++) cudaStreamCreate(&streams[i]);
   // supposedly cublas routines are non-blocking and will run
   // concurrently if possible, so no streams are needed
   for(i=0; i< nbatch; ++i) {
      // Set CUDA stream
      //cublasSetStream(handle, streams[i]);
      ap=&dA_cuda[i*n*n];
      bp=&db_cuda[i*n*m];
      stat = cublasDtrsm(handle, side, ul, trn, diag, n, m, &alpha, ap, n, bp, n);
   }
   cudaStatus = cudaDeviceSynchronize ();
   //free(streams);

#else
    int jobs_per_core = MAX(1,nbatch * m / (NCORE-1));
    int ncore = nbatch * m / jobs_per_core + 1;
    if (uplo == MagmaUpper) {
      if (trans) {
        dtrisolv_upper_t<<<1, (ncore)>>>(dA_cuda, db_cuda, n, m, jobs_per_core, nbatch, &fail);
      } else {
        dtrisolv_upper<<<1, (ncore)>>>(dA_cuda, db_cuda, n, m, jobs_per_core, nbatch, &fail);
      }
    }
    else {
      if (trans) {
        dtrisolv_lower_t<<<1, (ncore)>>>(dA_cuda, db_cuda, n, m, jobs_per_core, nbatch, &fail);
      } else {
        dtrisolv_lower<<<1, (ncore)>>>(dA_cuda, db_cuda, n, m, jobs_per_core, nbatch, &fail);
      }
    }
    cudaDeviceSynchronize();
#endif
    cudaMemcpy(db, db_cuda , bsize, cudaMemcpyDeviceToHost);
    cudaFree(dA_cuda);
    cudaFree(db_cuda);
#if USE_CUBLAS
    cublasDestroy(handle);
#endif
    
    *info = fail;
    return *info;
} 

extern "C" magma_int_t
smegma_dtri_solv( magma_uplo_t uplo, magma_int_t trans, magma_int_t n, magma_int_t m,
    DPTR dA,  DPTR db,   magma_int_t nbatch,  magma_int_t *info)
{
    magma_mode_t mode = MagmaHybrid;
    magma_dtri_solv_LL_expert_gpu_shared(uplo, trans, n, m, dA, db, nbatch, info, mode);
    return *info;
}


