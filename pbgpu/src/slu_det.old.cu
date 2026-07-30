#include <iostream>
#include <stdio.h>
#include <math.h>
#include "magma_internal.h"
#include <cuda.h>
#include "pbgpu_vars.h"


#define MAX(a,b) ( (a)>(b) ? (a) : (b))
#define MIN(a,b) ( (a)<(b) ? (a) : (b))

#define USE_CUSOLVER 1

#if USE_CUSOLVER 
   #include "cublas_v2.h"
   #include <cuda_runtime.h>
   #include <cusolverDn.h>
   #include <cuComplex.h>
   #define CHECK_CUDA(x) if((x)!=cudaSuccess){printf("CUDA error\n"); exit(1);}
   #define CHECK_CUSOLVER(x) if((x)!=CUSOLVER_STATUS_SUCCESS){printf("CUSOLVER error\n"); exit(1);}
#endif

#define USE_INV 1
#define DTYPE float
#define TINY 1e-28

__global__
void expandComplexToReal(
    const cuFloatComplex* A,
    float* Ar,
    int N,
    int B)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int total = B * N * N;
    if (idx >= total) return;

    int k = idx;
    int i = k % N;
    k /= N;
    int j = k % N;
    int b = k / N;

    const cuFloatComplex z = A[idx];

    float ar = cuCrealf(z);
    float ai = cuCimagf(z);

    int ld = 2 * N;

    float* Arb = Ar + (size_t)b * ld * ld;

    // storing with transose:
    Arb[j       + ld*(i      )] =  ar;
    Arb[j + N   + ld*(i      )] = -ai;
    Arb[j       + ld*(i + N  )] =  ai;
    Arb[j + N   + ld*(i + N  )] =  ar;

}


__global__
void conjugate_kernel(cuFloatComplex *A, size_t n)
{
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) A[i].y = -A[i].y;
}

// kernel: extract diagonal of LU
__global__
void  extractDiag( cuFloatComplex *A, cuFloatComplex *diag, int N, int B) {
              int b = blockIdx.x;
              int i = threadIdx.x;
              if(b < B && i < N){
                  diag[b*N + i] = A[b*N*N + i*N + i];
              }
};

__device__
void lubksb_(DTYPE *a, int n, DTYPE *indx, DTYPE *b) {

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


__device__
void ludcmp(DTYPE *a, int n, DTYPE *ld, DTYPE * indx, DTYPE *vv) {

    int i,imax=0,j,k;
    DTYPE big,dum,sum,temp;

    *ld=0.0;
    for (i=0;i<n;i++) {
        big=0.0;
        for (j=0;j<n;j++) if ((temp=fabs(a[i*n+j])) > big) big=temp;
        if (big == 0.0) printf("Singular matrix in routine LUDCMP\n");
        vv[i]=1.0/big;
    }
   for (j=0;j<n;j++) {
        for (i=0;i<j;i++) {
            sum=a[i*n+j];
            for (k=0;k<i;k++) sum -= a[i*n+k]*a[k*n+j];
            a[i*n+j]=sum;
        }
        big=0.0;
        for (i=j;i<n;i++) {
            sum=a[i*n+j];
            for (k=0;k<j;k++) sum -= a[i*n+k]*a[k*n+j];
            a[i*n+j]=sum;
            if ( (dum=vv[i]*fabs(sum)) >= big) {
                big=dum;
                imax=i;
            }
        }
        if (j != imax) {
            for (k=0;k<n;k++) {
                dum=a[imax*n+k];
                a[imax*n+k]=a[j*n+k];
                a[j*n+k]=dum;
            }
            /*  *d = -(*d); */
            vv[imax]=vv[j];
        }
        indx[j]=imax;
        if (a[j*n+j] == 0.0) a[j*n+j]=TINY;
        /*  *d *= a[j*n+j]; */
        *ld += log(fabs(a[j*n+j]));
        if (j != (n-1)) {
            dum=1.0/(a[j*n+j]);
            for (i=j+1;i<n;i++) a[i*n+j] *= dum;
        }
    }

#if USE_INV 
    // compute inverse store in work  */
    for(j=0; j<n; ++j) {
        for(i=0; i<n; ++i) vv[i+n*j] = 0.0;
        vv[j+n*j] = 1.0;
        lubksb_(a,n,indx,&vv[n*j]);
    }
    for(i=0; i<n*n; ++i) a[i] = vv[i];
#endif
}

#undef TINY 

__global__
void A_xc(DTYPE *A,  DTYPE *x, DTYPE *y, int N, int nbatch, int *fail)  {
    int i,j;
    DTYPE  *Ap, *xp, *yp;
    int  isamp;
    DTYPE s;

    isamp = blockIdx.x * blockDim.x + threadIdx.x;
    if (isamp >= nbatch) return;

    Ap = &A[isamp*N*N*2];
    xp = &x[isamp*N*2];
    yp = &y[isamp*N*2];

    // y = A * x (complex)
    //      yr = Ar*xr+Ai*xi
    //      yi = -Ai*xr+Ar*xi

    //yr = Ar*xr 
    for(i=0; i<N; ++i) {
       for(s=j=0; j<N; ++j) s +=  xp[j*2] * Ap[(j+N*i)*2];
       yp[i*2]= s;
    }
    //yr += Ai*xi 
    for(i=0; i<N; ++i) {
       for(s=j=0; j<N; ++j) s += xp[j*2+1] * Ap[(j+N*i)*2+1];
       yp[i*2] +=  s;
    }
    //yi = -Ai*xr 
    for(i=0; i<N; ++i) {
       for(s=j=0; j<N; ++j) s += xp[j*2] * Ap[(j+N*i)*2+1];
       yp[i*2+1] = - s;
    }
    //yi += Ar*xi 
    for(i=0; i<N; ++i) {
       for(s=j=0; j<N; ++j) s += xp[j*2+1] *  Ap[(j+N*i)*2];
       yp[i*2+1] +=  s;
    }
}


#define C_IDX(i,j) ((i)*n+(j))
__global__
void lu_det(DTYPE *A,  DTYPE *x, DTYPE *y, DTYPE *dld, DTYPE *B, DTYPE *dpiv, int N, 
          int nbatch, int complx, int igen, DTYPE *work, int *fail)  {
    int i,j;
    DTYPE  *Ap, *Bp, *dldp, *wp, *piv, *xp, *yp;
    int  isamp;
    DTYPE s;

    isamp = blockIdx.x * blockDim.x + threadIdx.x;
    if (isamp >= nbatch) return;

    //printf("Core %d, complx=%d\n",isamp, complx);
    if(complx) {
        Ap = &A[isamp*N*N*2];
        Bp = &B[isamp*N*N*2*2];
#if USE_INV 
        wp = &work[isamp*N*2*N*2];
#else
        wp = &work[isamp*N*2];
#endif
        dldp = &dld[isamp];
        piv = &dpiv[isamp*N*2];
        xp = &x[isamp*N*2];
        yp = &y[isamp*N*2];

        // y = A * x (complex)
        //      yr = Ar*xr+Ai*xi
        //      yi = -Ai*xr+Ar*xi

        //yr = Ar*xr 
        for(i=0; i<N; ++i) {
           for(s=j=0; j<N; ++j) s +=  xp[j*2] * Ap[(j+N*i)*2];
           yp[i*2]= s;
        }
        //yr += Ai*xi 
        for(i=0; i<N; ++i) {
           for(s=j=0; j<N; ++j) s += xp[j*2+1] * Ap[(j+N*i)*2+1];
           yp[i*2] +=  s;
        }
        //yi = -Ai*xr 
        for(i=0; i<N; ++i) {
           for(s=j=0; j<N; ++j) s += xp[j*2] * Ap[(j+N*i)*2+1];
           yp[i*2+1] = - s;
        }
        //yi += Ar*xi 
        for(i=0; i<N; ++i) {
           for(s=j=0; j<N; ++j) s += xp[j*2+1] *  Ap[(j+N*i)*2];
           yp[i*2+1] +=  s;
        }

        if(igen) {
            // let B be the 2N x 2N expansion of A = [Ar, Ai; -Ai, Ar]
            for(i=0; i<N; ++i) {
               // part Ar:
               for(j=0; j<N; ++j) Bp[j+2*N*i]=Ap[(j+N*i)*2] ;
               for(j=0; j<N; ++j) Bp[j+N+2*N*(i+N)]=Ap[(j+N*i)*2] ;
               // part Ai:
               for(j=0; j<N; ++j) Bp[j+2*N*(i+N)]=Ap[(j+N*i)*2+1] ;
               for(j=0; j<N; ++j) Bp[j+N+2*N*i]= - Ap[(j+N*i)*2+1] ;
            }
    
            // LU(A) --> A
            // log det(A) --> dld
            ludcmp(Bp, 2*N, dldp, piv, wp);
            *dldp /= 2;
        }
    } else {
        Ap = &A[isamp*N*N];
        Bp = &B[isamp*N*N];
#if USE_INV 
        wp = &work[isamp*N*N];
#else
        wp = &work[isamp*N];
#endif
        dldp = &dld[isamp];
        piv = &dpiv[isamp*N];
        xp = &x[isamp*N];
        yp = &y[isamp*N];
        // y = A * x
        for(i=0; i<N; ++i) {
           for(s=j=0; j<N; ++j) {
              s +=  xp[j] *  Ap[j+N*i];
           }
           yp[i]= s;
        }
        // LU(A) --> A
        // log det(A) --> dld
        ludcmp(Ap, N, dldp, piv, wp);


    }
}
        
extern "C" magma_int_t
pbgpu_slu_det_(
    magmaFloat_ptr dA, 
    magmaFloat_ptr dx, 
    magmaFloat_ptr dy, 
    magmaFloat_ptr dld, 
    magmaFloat_ptr dB, 
    magmaFloat_ptr dpiv, 
    magma_int_t N, 
    int nbatch,  
    int complx,  
    int igen,  
    magma_int_t *info)
{


#if USE_CUSOLVER 
    int fail=0;
    int i, B=nbatch;
    int *d_pivots;
    int *d_info;
    cudaError_t err;
    //cusolverDnHandle_t handle;
    //cusolverDnCreate(&handle);
    err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 1: CUDA error: %s\n", cudaGetErrorString(err));
    cublasHandle_t chandle;
    //printf("Handle\n");
    cublasCreate(&chandle);
    cublasStatus_t stat;
    err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 2: CUDA error: %s\n", cudaGetErrorString(err));
    //printf("Entry\n");
    if(complx) {
          cuFloatComplex *dA_cuda, *dx_cuda, *dy_cuda;
          DTYPE *dB_cuda; 
          cuFloatComplex* d_Ainv;
          cudaMallocManaged(&dx_cuda, B*N*sizeof(cuFloatComplex));
          err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 3: CUDA error: %s\n", cudaGetErrorString(err));
          cudaMallocManaged(&dy_cuda, B*N*sizeof(cuFloatComplex));
          err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 4: CUDA error: %s\n", cudaGetErrorString(err));
          cudaMalloc(&dA_cuda,  B*N*N*sizeof(cuFloatComplex));
          err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 5: CUDA error: %s\n", cudaGetErrorString(err));

          // copy data from host
          //cudaMemcpy(dA_cuda , dA, B*N*N*sizeof(cuFloatComplex), cudaMemcpyDefault);
          cudaMemcpy(dA_cuda , dA, B*N*N*sizeof(cuFloatComplex), cudaMemcpyDefault);
          err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 6: CUDA error: %s\n", cudaGetErrorString(err));
          cudaMemcpy(dx_cuda , dx, B*N*sizeof(cuFloatComplex), cudaMemcpyHostToDevice);
          err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 7: CUDA error: %s\n", cudaGetErrorString(err));

          // conjugate A
          size_t n = (size_t)B * N * N;
          int threads = NCORE;
          int blocks = (n + threads - 1) / threads;
          conjugate_kernel<<<blocks, threads>>>(dA_cuda, n);
          err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 8: CUDA error: %s\n", cudaGetErrorString(err));
          cudaDeviceSynchronize();

          // ----------------------------
          // MATRIX × VECTOR
          // ----------------------------
          // compute A * x (batched GEMV via cuBLAS recommended)
           // Note: actually I need A.T * x, which is what A_xc implements.
          const cuFloatComplex alpha = make_cuFloatComplex(1.0, 0.0);
          const cuFloatComplex beta  = make_cuFloatComplex(0.0, 0.0);
          long long int strideA = (long long)N * N;
          long long int stridex = (long long)N;
          long long int stridey = (long long)N;
          stat = cublasCgemvStridedBatched( chandle, CUBLAS_OP_T, N, N, &alpha, dA_cuda,
                   N,          strideA, dx_cuda, 1,          stridex, &beta, dy_cuda, 1, stridey, B);
          if (stat != CUBLAS_STATUS_SUCCESS) printf("cublas error\n");
          cudaDeviceSynchronize();
          cudaMemcpy(dy, dy_cuda , B*N*sizeof(cuFloatComplex), cudaMemcpyDeviceToHost);
          err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 9: CUDA error: %s\n", cudaGetErrorString(err));
          if(igen) {
              cudaMalloc(&d_info, B*sizeof(int));
              cudaMalloc(&d_pivots, B*N*sizeof(int));

              // create pointer array for LU
              cuFloatComplex **h_Aarray = (cuFloatComplex**)malloc(B*sizeof(cuFloatComplex*));
              cuFloatComplex **d_Aarray;
              cudaMalloc(&d_Aarray, B*sizeof(cuFloatComplex*));
              for(i=0;i<B;i++){
                    h_Aarray[i] = dA_cuda + i*N*N;
              }
              cudaMemcpy(d_Aarray, h_Aarray, B*sizeof(cuFloatComplex*), cudaMemcpyHostToDevice);

 
              // LU decomp
              stat = cublasCgetrfBatched( chandle, N, d_Aarray, N, d_pivots, d_info, B);
              if (stat != CUBLAS_STATUS_SUCCESS) printf("cublas error\n");
              cudaDeviceSynchronize();

              // ----------------------------
              // LOG DETERMINANT (GPU kernel)
              // ----------------------------
              // simplest: copy diagonal U back (minimal version)
              cuFloatComplex *h_diag = (cuFloatComplex*)malloc(B*N*sizeof(cuFloatComplex));
              cuFloatComplex *d_diag;
              cudaMalloc(&d_diag, B*N*sizeof(cuFloatComplex));
              err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 10: CUDA error: %s\n", cudaGetErrorString(err));

              extractDiag<<<B, N>>>(dA_cuda, d_diag, N, B);
              cudaDeviceSynchronize();
              err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 11: CUDA error: %s\n", cudaGetErrorString(err));
              cudaMemcpy(h_diag, d_diag, B*N*sizeof(cuFloatComplex), cudaMemcpyDeviceToHost);
              DTYPE *logdet = (DTYPE*)malloc(B*sizeof(DTYPE));
              for(int b=0;b<B;b++){
                  DTYPE sum = 0.0;
                  for(int i=0;i<N;i++){
                      sum += log(cuCabsf(h_diag[b*N + i]));
                  }
                  if (isnan(sum) || isinf(sum)) {
                     *info = 1;
                     printf("slu_det: Nan/Inf in log det\n");
                     sum=0;
                  }
                  logdet[b] = sum;
              }
              err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 12: CUDA error: %s\n", cudaGetErrorString(err));
              cudaMemcpy(dld, logdet , B*sizeof(DTYPE), cudaMemcpyDefault);
              err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 13: CUDA error: %s\n", cudaGetErrorString(err));
    
              // Inverse of A : LU decomp already stored in d_Aarray
    
              // first create index array
              cudaMalloc(&d_Ainv, B * N * N * sizeof(cuFloatComplex));
              cuFloatComplex** d_Ainvarray;
              cudaMalloc(&d_Ainvarray, B * sizeof(cuFloatComplex*));
              err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 14: CUDA error: %s\n", cudaGetErrorString(err));
              cuFloatComplex **h_Ainvarray = (cuFloatComplex **)malloc(B * sizeof(cuFloatComplex *));
              for (int b = 0; b < B; ++b)
                  h_Ainvarray[b] = d_Ainv + b * N * N;
    
              cudaMemcpy(d_Ainvarray, h_Ainvarray, B * sizeof(cuFloatComplex *), cudaMemcpyHostToDevice);
              err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 15: CUDA error: %s\n", cudaGetErrorString(err));
    
              // perform the inverse
              stat = cublasCgetriBatched(chandle, N, (const cuFloatComplex**)d_Aarray, N, d_pivots, d_Ainvarray, N, d_info, B);
              if (stat != CUBLAS_STATUS_SUCCESS) printf("cublas error\n");
              err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 15b: CUDA error: %s\n", cudaGetErrorString(err));
              cudaDeviceSynchronize();
              err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 16: CUDA error: %s\n", cudaGetErrorString(err));
    
              // expand to real
              cudaMallocManaged(&dB_cuda, B*2*N*2*N*sizeof(DTYPE));
              err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 17: CUDA error: %s\n", cudaGetErrorString(err));
              {
                 int total = B * N * N;
                 int threads = NCORE;
                 int blocks = (total + threads - 1) / threads;
                 expandComplexToReal<<<blocks,threads>>>( d_Ainv, dB_cuda, N, B);
              }
              err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 18: CUDA error: %s\n", cudaGetErrorString(err));
              cudaDeviceSynchronize();

              cudaMemcpy(dB, dB_cuda , B*2*N*2*N*sizeof(DTYPE), cudaMemcpyDeviceToHost );
              err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 19: CUDA error: %s\n", cudaGetErrorString(err));
              cudaFree(dB_cuda);
              cudaFree(d_diag);
              free(h_diag);
              free(h_Ainvarray);
              cudaFree(d_Aarray);
              cudaFree(d_Ainv);
              cudaFree(d_Ainvarray);
              cudaFree(d_info);
              cudaFree(d_pivots);
              free(h_Aarray);
              free(logdet);
          }
          cudaFree(dA_cuda);
          cudaFree(dx_cuda);
          cudaFree(dy_cuda);
          err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 26: CUDA error: %s\n", cudaGetErrorString(err));
    }
    //cusolverDnDestroy(handle);
    err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 27: CUDA error: %s\n", cudaGetErrorString(err));
    cublasDestroy(chandle);
    err = cudaGetLastError(); if (err != cudaSuccess) printf("slu_det 28: CUDA error: %s\n", cudaGetErrorString(err));
#else
    int fail=0, asize, bsize, dsize, psize, xsize, wsize;
    int i, cores_per_block, nblock, B=nbatch;
    if(complx) {
          asize= nbatch*N*N*2*sizeof(DTYPE);
          bsize= nbatch*2*N*2*N*sizeof(DTYPE);
          dsize= nbatch*sizeof(DTYPE);
          xsize= nbatch*N*2*sizeof(DTYPE);
          psize= nbatch*N*2*sizeof(DTYPE);
          #if USE_INV
             wsize= nbatch*2*N*2*N*sizeof(DTYPE);
          #else
             wsize= nbatch*2*N*sizeof(DTYPE);
          #endif
    } else {
          asize= nbatch*N*N*sizeof(DTYPE);
          bsize= asize;
          dsize= nbatch*sizeof(DTYPE);
          xsize= nbatch*N*sizeof(DTYPE);
          psize= nbatch*N*sizeof(DTYPE);
          #if USE_INV
             wsize= nbatch*N*N*sizeof(DTYPE);
          #else
             wsize= nbatch*N*sizeof(DTYPE);
          #endif
    }


    *info = 0;
    
    cudaMallocManaged(&work, wsize);
    cudaMallocManaged(&dA_cuda, asize);
    cudaMallocManaged(&dB_cuda, bsize);
    cudaMallocManaged(&dld_cuda, dsize);
    cudaMallocManaged(&dpiv_cuda, psize);
    cudaMallocManaged(&dx_cuda, xsize);
    cudaMallocManaged(&dy_cuda, xsize);

    cudaMemcpy(dA_cuda , dA, asize, cudaMemcpyHostToDevice);
    cudaMemcpy(dx_cuda , dx, xsize, cudaMemcpyHostToDevice);

    cores_per_block = MIN(NCORE,nbatch);
    nblock = 1+(nbatch-1)/cores_per_block;
    //nblock = 1;
    //cores_per_block =nbatch;

    //printf("Launching %d threads in %d blocks, %d cores per block\n",nbatch,nblock,cores_per_block);
    
    lu_det<<<nblock, cores_per_block>>>(dA_cuda, dx_cuda, dy_cuda, dld_cuda, dB_cuda, 
                 dpiv_cuda, N,  nbatch, complx , igen, work, &fail);

    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("slu_det: CUDA error: %s\n", cudaGetErrorString(err));
    }


    if(complx) {
       cudaMemcpy(dB, dB_cuda , bsize, cudaMemcpyDeviceToHost);
    }else {
       // note: copying A ---> B (is done in place)  
       cudaMemcpy(dB, dA_cuda , bsize, cudaMemcpyDeviceToHost);
    }
    cudaMemcpy(dld, dld_cuda , dsize, cudaMemcpyDeviceToHost);
    cudaMemcpy(dpiv, dpiv_cuda , psize, cudaMemcpyDeviceToHost);
    cudaMemcpy(dy, dy_cuda , xsize, cudaMemcpyDeviceToHost);

    cudaFree(dA_cuda);
    cudaFree(dB_cuda);
    cudaFree(dld_cuda);
    cudaFree(dpiv_cuda);
    cudaFree(dx_cuda);
    cudaFree(dy_cuda);
    cudaFree(work);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("slu_det (2): CUDA error: %s\n", cudaGetErrorString(err));
    }
#endif
    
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
pbgpu_slu_det( magmaFloat_ptr dA, magmaFloat_ptr dx, magmaFloat_ptr dy, magmaFloat_ptr dld, magmaFloat_ptr dB, magmaFloat_ptr dpiv, magma_int_t N, int nbatch,  int complx, int igen, magma_int_t *info)
{
    pbgpu_slu_det_(dA, dx, dy, dld, dB, dpiv, N, nbatch, complx, igen, info);
    return *info;
}

