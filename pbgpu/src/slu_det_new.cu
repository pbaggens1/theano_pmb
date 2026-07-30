#include <iostream>
#include <math.h>
#include "magma_internal.h"
#include <cuda.h>
#include "pbgpu_vars.h"

#define MAX(a,b) ( (a)>(b) ? (a) : (b))
#define MIN(a,b) ( (a)<(b) ? (a) : (b))

#define USE_CUSOLVER 0

#if USE_CUSOLVER 
#include  <cuda_runtime.h>
#include <cusolverDn.h>
#endif

#define USE_INV 1
#define DTYPE float
#define TINY 1e-28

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


#define C_IDX(i,j) ((i)*n+(j))
__global__
void lu_det(DTYPE *A,  DTYPE *x, DTYPE *y, DTYPE *dld, DTYPE *B, DTYPE *dpiv, int N, 
          int nbatch, int complx, DTYPE *work, int *fail)  {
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
    magma_int_t *info)
{

    /* Local variables */
    DTYPE *dA_cuda, *dB_cuda, *dld_cuda, *dx_cuda, *dy_cuda, *dpiv_cuda, *work; 
    int fail=0, asize, bsize, dsize, psize, xsize, wsize;
    int cores_per_block, nblock;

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

    //cores_per_block = MIN(NCORE,nbatch);
    //nblock = 1+(nbatch-1)/cores_per_block;
    nblock = 1;
    cores_per_block =nbatch;

    printf("Launching %d threads in %d blocks, %d cores per block\n",nbatch,nblock,cores_per_block);
    
    lu_det<<<nblock, cores_per_block>>>(dA_cuda, dx_cuda, dy_cuda, dld_cuda, dB_cuda, 
                 dpiv_cuda, N,  nbatch, complx , work, &fail);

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
pbgpu_slu_det( magmaFloat_ptr dA, magmaFloat_ptr dx, magmaFloat_ptr dy, magmaFloat_ptr dld, magmaFloat_ptr dB, magmaFloat_ptr dpiv, magma_int_t N, int nbatch,  int complx, magma_int_t *info)
{
    pbgpu_slu_det_(dA, dx, dy, dld, dB, dpiv, N, nbatch, complx, info);
    return *info;
}

