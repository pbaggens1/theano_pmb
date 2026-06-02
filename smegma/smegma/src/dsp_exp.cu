#include <iostream>
#include <math.h>
#include "magma_internal.h"
#include <cuda.h>
#include "smegma_vars.h"

#define DEBUG 0
#define CUTLASS 0
#define CUBLAS 0
#if CUTLASS
    #include <vector>
    #include "cutlass/gemm/device/gemm.h"
#endif
#define TOL 1e-10
#define EPS 1e-11
#define CFAC 5.0e7

/*
__device__ void ReferenceGemm_kernel( int M, int N, int K, double alpha, double const *A, int lda,
    double const *B, int ldb, double beta, double *C, int ldc) {
    double accumulator = 0;
    for (int k = 0; k < K; ++k) {
      accumulator += A[i + k * lda] * B[k + j * ldb];
    }
    C[i + j * ldc] = alpha * accumulator + beta * C[i + j * ldc];
}
*/


#define DTYPE double
#define DPTR magmaDouble_ptr 


#if CUBLAS
    #include <cuda_runtime.h>
    #include "cublas_v2.h"
#endif

__device__
void apply_nonlin4(DTYPE a, DTYPE k, DTYPE *h, DTYPE *dh) {
    DTYPE u;
    u=1-2*a;
    *h = k/u;
    *dh = 2*(*h)/u;
}


/* This program solves 
   A * x = b   for x, where A is symmetric PD
               A gets set to cholesky decomp C
               b gets over-written with x
               c is the intermediate  x solution t
                    c = C\b
*/
#define C_IDX(i,j) ((i)*n+(j))
__device__
DTYPE chol_lower(DTYPE *Ap, DTYPE *bp, DTYPE *cp, int n, int m, int *fail, int isamp, int Lwork, DTYPE *Work_cuda) {
    int i,j,k;
    DTYPE ldet=0;
    double r;
    double x;
    //cudaError_t result;


    /* Compute the Cholesky Decomposition -> Ap  */
    for(j=0; j<n; ++j) {
       x = Ap[C_IDX(j,j)];
       #if CUTLASS
          /*
          Gemm( int M, int N, int K, double alpha, double const *A, int lda,
              double const *B, int ldb, double beta, double *C, int ldc) {
              double accumulator = 0;
           for(i=0; i<M; ++i) {
              for(j=0; j<N; ++j) {
                 for (int k = 0; k < K; ++k) {
                   accumulator += A[i + k * lda] * B[k + j * ldb];
                 }
                 C[i + j * ldc] = alpha * accumulator + beta * C[i + j * ldc];
              }
           }
          }
          */
          result = CutlassSgemmNN(1, 1, j, 1, &Ap[C_IDX(j,k)], 1, &Ap[C_IDX(j,k)], 1, 0, &x, 1);

       #else
          for(k=0; k<j; ++k)  x -= Ap[C_IDX(j,k)]*Ap[C_IDX(j,k)];
       #endif
       if(x<=0) {
          printf("chol_lower: NOT PosDef\n");
          *fail=1;
          return(-1e9);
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
        x =  bp[k];
        for (j=0; j<k; ++j) x -= bp[j]*Ap[C_IDX(k,j)];
        x /= Ap[C_IDX(k,k)];
        cp[k]=bp[k]=x;
    }
    /* solve for final column vector solution */
    for(k=n-1; k>=0; --k) {
        x=bp[k];
        for(j=k+1; j<n; ++j) {
            x -= bp[j] * Ap[C_IDX(j,k)];
        }
        x /= Ap[C_IDX(k,k)];
        bp[k]=x;
    }
   return(ldet);
}



/*  Computes the saddle point lam for z=W'*x and the exponential distribution with DOF k
*/
__global__
void sp_exp(DTYPE *z_in, DTYPE *W, DTYPE *w_in, DTYPE *xp_in, DTYPE *dy_in, DTYPE *lam_in, DTYPE *ldetr_in, DTYPE *tlam_in, DTYPE *dcz_in, 
        DTYPE *err_in, DTYPE *Cll_in, DTYPE *c_in, DTYPE *dl_in, int n, DTYPE *k, int dim, int Lwork, DTYPE *Work_cuda) {

    // z   = (input) (dim,)
    // W   = (input) (n,dim)
    // lam = (output) (dim,)
    // ldetr = (output) (1,)
    // 
    // w    = (work array) (n,)
    // xp   = (work array) (n,)
    // dy   = (work array) (n,)
    // tlam = (work array) (dim,)
    // dcz  = (work array) (dim,)
    // dl   = (work array) (dim,)
    // err  = (work array) (dim,)
    // Cll  = (work array) (dim,dim)
    // c    = (work array) (dim,)
    // k    = (n,)
    int iter,i,j,l,fail=0;
    DTYPE step=.5,emin,etot,wmax,z2;
    double s;
    int isamp;
    //const char uplo=1;
    //int info;
    double wlim = (1.0-EPS)/2.0;

    DTYPE *z, *w, *xp, *dy, *lam, *tlam, *dcz, *err, *Cll, *c,  *dl, *ldetr;
    isamp = threadIdx.x;
    z = &z_in[isamp*dim];
    c = &c_in[isamp*dim];
    lam = &lam_in[isamp*dim];
    dl = &dl_in[isamp*dim];
    ldetr = &ldetr_in[isamp];
    tlam = &tlam_in[isamp*dim];
    dcz = &dcz_in[isamp*dim];
    err = &err_in[isamp*dim];
    Cll= &Cll_in[isamp*dim*dim];
    w = &w_in[isamp*n];
    xp = &xp_in[isamp*n];
    dy = &dy_in[isamp*n];

    for(z2=j=0;j<dim; ++j) {
            z2 += z[j]*z[j];
            tlam[j]=lam[j] = 0;
    }

    for(iter=0; iter<50000; ++iter) {

       // w = T.dot(lam.reshape(oshp), W.T)
       wmax=-1e30;
       for(i=0;i<n; ++i) {
          for(s=j=0;j<dim; ++j) s += tlam[j] * W[i*dim+j]; 
          if (s > wmax)  wmax=s;
          w[i]=s;
       }
       if (wmax > wlim) {
          #if DEBUG>1 
              //if(isamp==14 && iter>=0) printf("WMAX, (%d)=%24.16f\n",iter,wmax);
              if(iter>1000) printf("WMAX, (%d,%d)=%24.16f\n",isamp,iter,wmax);
          #endif
         step=step/6;
         for(j=0;j<dim; ++j) tlam[j] = lam[j] + dl[j]*step;
         continue;
       }

       // xp,dy,ddy=apply_nonlin2(w,lyr.nonlin[0],s2=s2)
       for(i=0;i<n; ++i) apply_nonlin4(w[i], k[i], &xp[i], &dy[i]);

       //dcz = T.dot(xp, W)
       for(j=0;j<dim; ++j) {
          for(s=i=0;i<n; ++i) s += xp[i] * W[i*dim+j]; 
          dcz[j]=s;
       }

       //er = z.reshape(oshp)-dcz.reshape(oshp)
       for(etot=j=0;j<dim; ++j) {
              err[j]=z[j]-dcz[j];
              etot += err[j]*err[j];
              dl[j]=err[j]; // store for use in chol_lower
       }
       if (iter==0) emin=etot;

       if (etot > emin) {
         step=step/6;
         #if DEBUG>1 
            //if(isamp==14 && iter>=0) printf("FAIL, e2(%d)=%24.16f, step=%f\n",iter,etot/z2,step);
            if(iter>1000) printf("FAIL, e2(%d,%d)=%24.16f, step=%f\n",isamp,iter,etot/z2,step);
         #endif
         for(j=0;j<dim; ++j) tlam[j]=lam[j]+dl[j]*step;
         continue;
       } else {
          #if DEBUG>1 
             //if(isamp==14 && iter>=0) printf("SUCCESS, e2(%d)=%24.16f, step=%f\n",iter,etot/z2,step);
             if(iter>1000) printf("SUCCESS, e2(%d,%d)=%24.16f, step=%f\n",isamp,iter,etot/z2,step);
          #endif
          for(j=0;j<dim; ++j) lam[j] = tlam[j];
          emin=etot;
          step=step*1.7;
          if (step>1.) step=1.;
          if (etot/z2 < TOL) {
              #if DEBUG 
                  printf("CONVERGED, e2(%d,%d)=%24.16f\n",isamp,iter,etot/z2);
              #endif
              break;
          }
       }
      
       //Cll=T.dot(LA,W).reshape( (nb,dim,dim))
       for(j=0;j<dim; ++j) {
          for(l=j;l<dim; ++l) {
              for(s=i=0;i<n; ++i) s += W[i*dim+j] *  W[i*dim+l] * dy[i]; 
              Cll[j+l*dim]=Cll[l+j*dim]=s;
          }
       }
       // Matrix conditioning (insures positive definite)
       for(s=j=0;j<dim; ++j) if (Cll[j+j*dim]>s) s=Cll[j+j*dim];
       for(j=0;j<dim; ++j) Cll[j+j*dim] += s/CFAC;

       /* 
           chol_lower(A, b, c, n, dim);
          This program solves 
          A * x = b   for x, where A is symmetric PD
                A gets set to cholesky decomp C
                b gets over-written with x
                c is the intermediate  x solution t
               c = C\b
       */
       *ldetr=chol_lower(Cll, dl, c, dim, dim, &fail, isamp, Lwork, Work_cuda);
       //if(isamp==0) {
       //     for(i=0; i<dim; ++i) printf("dl(%d)=%16.8f\n",i,dl[i]);
       //}

       for(j=0;j<dim; ++j) tlam[j] = lam[j] + dl[j]*step;
    }
}


extern "C" magma_int_t
magma_dsp_exp_shared(
    DPTR dW, DPTR dz, DPTR dlam, DPTR dCll, DPTR dldetr, DPTR dk, magma_int_t N, magma_int_t M, magma_int_t nbatch,  magma_int_t *info,  magma_mode_t mode)
{

    /* Local variables */
    DTYPE *dW_cuda, *dz_cuda, *dlam_cuda, *dldetr_cuda, *dw_cuda,*dxp_cuda,*ddy_cuda,*dtlam_cuda,*ddcz_cuda,*ddl_cuda,*derr_cuda,*dCll_cuda,*dc_cuda,*dk_cuda;
    int z_size= nbatch*M*sizeof(DTYPE);
    int W_size= N*M*sizeof(DTYPE);
    int x_size= nbatch*N*sizeof(DTYPE);
    DTYPE * Work_cuda=0;
    int Lwork=0;
    *info = 0;
    if (*info != 0) {
        return *info;
    }
    cudaMallocManaged(&dW_cuda, W_size);
    cudaMallocManaged(&dldetr_cuda, nbatch*sizeof(DTYPE));
    cudaMallocManaged(&dz_cuda, z_size);
    cudaMallocManaged(&dk_cuda, N*sizeof(DTYPE));
    cudaMallocManaged(&dlam_cuda, z_size);
    cudaMallocManaged(&dw_cuda, x_size);
    cudaMallocManaged(&dxp_cuda, x_size);
    cudaMallocManaged(&ddy_cuda, x_size);
    cudaMallocManaged(&dtlam_cuda, z_size);
    cudaMallocManaged(&ddcz_cuda, z_size);
    cudaMallocManaged(&ddl_cuda, z_size);
    cudaMallocManaged(&dc_cuda, z_size);
    cudaMallocManaged(&derr_cuda, z_size);
    cudaMallocManaged(&dCll_cuda, nbatch*M*M*sizeof(DTYPE));

    // inputs
    cudaMemcpy(dz_cuda , dz, z_size, cudaMemcpyHostToDevice);
    cudaMemcpy(dW_cuda , dW, W_size, cudaMemcpyHostToDevice);
    cudaMemcpy(dk_cuda , dk, N*sizeof(DTYPE), cudaMemcpyHostToDevice);
    
    sp_exp <<<1, (nbatch)>>> (dz_cuda, dW_cuda, dw_cuda, dxp_cuda, ddy_cuda, dlam_cuda, dldetr_cuda, dtlam_cuda, ddcz_cuda, derr_cuda, dCll_cuda, dc_cuda, ddl_cuda, N, dk_cuda, M, Lwork, Work_cuda);

    cudaDeviceSynchronize();

    // outputs
    cudaMemcpy(dlam, dlam_cuda , z_size, cudaMemcpyDeviceToHost);
    cudaMemcpy(dldetr, dldetr_cuda , nbatch*sizeof(DTYPE), cudaMemcpyDeviceToHost);
    cudaMemcpy(dCll, dCll_cuda , nbatch*M*M*sizeof(DTYPE), cudaMemcpyDeviceToHost);

    cudaFree(dW_cuda);
    cudaFree(dz_cuda);
    cudaFree(dk_cuda);
    cudaFree(dlam_cuda);
    cudaFree(dldetr_cuda);
    cudaFree(dw_cuda);
    cudaFree(dxp_cuda);
    cudaFree(ddy_cuda);
    cudaFree(dtlam_cuda);
    cudaFree(ddcz_cuda);
    cudaFree(ddl_cuda);
    cudaFree(dc_cuda);
    cudaFree(derr_cuda);
    cudaFree(dCll_cuda);
    
    *info = 0;
    return *info;
} 

extern "C" magma_int_t
smegma_dsp_exp( DPTR dW, DPTR dz, DPTR dlam, DPTR dCll, DPTR dldetr, DPTR dk, magma_int_t N, magma_int_t M, magma_int_t nbatch,  magma_int_t *info)
{
    magma_mode_t mode = MagmaHybrid;
    magma_dsp_exp_shared(dW, dz, dlam, dCll, dldetr, dk, N, M, nbatch,  info,  mode);
    return *info;
}


