#include <iostream>
#include <math.h>
#include "magma_internal.h"
#include <cuda.h>
#include "smegma_vars.h"

#define MAX(a,b) ( (a)>(b) ? (a) : (b))
#define MIN(a,b) ( (a)<(b) ? (a) : (b))

//  if true, all nonlinearities in an NL layer are the same
//  (i.e. base NL). If false, there will be just one
//  NL of the base type, and the rest will be '5' (TED) 

#define DTYPE double

__device__
DTYPE apply_nl1(DTYPE x, int nl) {
  DTYPE x2,bet,z, sq2=1.414213562373095, sq2pi=2.506628274631000;
  switch(nl) {
    case 0:
       return(x);
    case 1:
        // SIGMOID
        return(1.0/(1.0+exp(-x)));
    case 5:
        // TED
        x2=x*x; bet=exp(x);
        z = x < -30.0 ? -1.0/x : x > 30.0 ? (x - 1.0)/x : fabs(x) < 0.05 ? 0.5 + x*(1.0/12.0-x2/720.0) : bet/(bet-1.0)-1.0/x;
        return(z);
    case 10:
        // TGAUSS
        x2=x*x; 
        z = x > 13.0 ? x : x < -13.0 ? (-1.0+(2.0-10.0/x2)/x2)/x  : x + exp(-x2/2.0)/(erfc(-x/sq2)/2.0)/sq2pi;
        return(z);
   case 11:
        x2=x*x; 
        z = x > 0 ? x2 : -x2;
        return(z);
    case 8:
        // SOFTPLUS
        z = x < -12.0 ? exp(x) : x > 12.0 ? x  :  log(1.0+exp(x));
        return(z);
  }
  return(0);
}

__device__
void comp_nl(DTYPE *x,  DTYPE *y, DTYPE *a, DTYPE *b,  DTYPE *w, int n, int m, int nl) {
   int i,j;
   DTYPE s,z,t,wsum;
   for(i=0; i<n; ++i) {
       for(wsum=j=0; j<m; ++j) wsum+=exp(w[j*n+i]);
       for(s=j=0; j<m; ++j) {
           z = exp(a[j*n+i])*x[i]+b[j*n+i];
           if (j==(m-1)) {
               t = apply_nl1(z, nl);
           } else {
               t = apply_nl1(z, 5);
           } 
           s += t*exp(w[j*n+i])/wsum;
       }
       y[i]=s;
   }
}


#define C_IDX(i,j) ((i)*n+(j))
// CUDA Kernel function to add the elements of two arrays on the GPU
__global__
void invt_nl(DTYPE *x, DTYPE *y, DTYPE *xmin, DTYPE *xmax, DTYPE *ytest, DTYPE *a, DTYPE *b,  DTYPE *w, int n, int m, int nl, int *fail)  {
    int it,i,j;
    DTYPE *xp, *yp, *xmaxp, *xminp, *ytp, e2, z2, xdelta=10;
    int isamp;
    // both x and y are assumed to be dimensioned (nbatch, n)

    isamp = threadIdx.x;
    xp = &x[isamp*n];
    yp = &y[isamp*n];
    xmaxp = &xmax[isamp*n];
    xminp = &xmin[isamp*n];
    ytp = &ytest[isamp*n];

    for(i=0; i<n; ++i)  {
          xp[i]=0;
          xmaxp[i]=xdelta;
          xminp[i]=-xdelta;
    }
    for(z2=i=0; i<n; ++i)  z2 += yp[i]*yp[i];
    #define NIT 500
    for(it=0; it<NIT; ++it) {
        comp_nl(xp,  ytp, a, b,  w, n, m, nl);
        e2=0;
        for(i=0; i<n; ++i) {
           e2 += (ytp[i] - yp[i])*(ytp[i] - yp[i]);
           if (ytp[i] < yp[i]) { 
              if ( xp[i] >= xmaxp[i] ) {
                  xmaxp[i] = xp[i] + xdelta;
                  xdelta *= 2;
              }
              xminp[i] = xp[i];
              xp[i] =  (xmaxp[i]+xp[i])/2;
           } else  { 
              if ( xp[i] <= xminp[i] ) {
                  xminp[i] = xp[i] - xdelta;
                  xdelta *= 2;
              }
              xmaxp[i] = xp[i];
              xp[i] =  (xminp[i]+xp[i])/2;
           } 
        }
        if (e2/z2 < .0000001 || it==(NIT-1) ) return;
    }
    return;
}

//void invt_nl(DTYPE *x, DTYPE *y, DTYPE *xmin, DTYPE *xmax, DTYPE *ytest, DTYPE *a, DTYPE *b, DTYPE *w, int n, int m, int nl, int *fail)  {
        
extern "C" magma_int_t
magma_dinv_nl_LL_expert_gpu_shared(
    magma_int_t n, magma_int_t m, magma_int_t nl, magma_int_t nbatch,
    magmaDouble_ptr da, magmaDouble_ptr db, magmaDouble_ptr dw, magmaDouble_ptr dx, magmaDouble_ptr dy, 
    magma_int_t *info,  magma_mode_t mode)
{

    /* Local variables */
    DTYPE *dx_cuda, *dy_cuda, *da_cuda, *db_cuda, *dw_cuda, *xmin_cuda, *xmax_cuda, *ytest_cuda;
    int fail=0, array_size= nbatch*n*sizeof(DTYPE), bsize= n*m*sizeof(DTYPE);

    *info = 0;

    cudaMallocManaged(&xmin_cuda, array_size);
    cudaMallocManaged(&xmax_cuda, array_size);
    cudaMallocManaged(&ytest_cuda, array_size);
    cudaMallocManaged(&dx_cuda, array_size);
    cudaMallocManaged(&dy_cuda, array_size);
    cudaMallocManaged(&da_cuda, bsize);
    cudaMallocManaged(&dw_cuda, bsize);
    cudaMallocManaged(&db_cuda, bsize);

    cudaMemcpy(da_cuda , da, bsize, cudaMemcpyHostToDevice);
    cudaMemcpy(db_cuda , db, bsize, cudaMemcpyHostToDevice);
    cudaMemcpy(dw_cuda , dw, bsize, cudaMemcpyHostToDevice);
    cudaMemcpy(dy_cuda , dy, array_size, cudaMemcpyHostToDevice);
    
    invt_nl<<<1, (nbatch)>>>(dx_cuda, dy_cuda, xmin_cuda, xmax_cuda, ytest_cuda, da_cuda, db_cuda, dw_cuda, n, m, nl, &fail);

    cudaDeviceSynchronize();

    cudaMemcpy(dx, dx_cuda , array_size, cudaMemcpyDeviceToHost);
    cudaFree(dy_cuda);
    cudaFree(dx_cuda);
    cudaFree(da_cuda);
    cudaFree(dw_cuda);
    cudaFree(db_cuda);
    cudaFree(ytest_cuda);
    cudaFree(xmax_cuda);
    cudaFree(xmin_cuda);
    
    *info = fail;
    return *info;
} 

extern "C" magma_int_t
smegma_dinv_nl(  magma_int_t n,  magma_int_t m,  magma_int_t nl, magma_int_t nbatch,
    magmaDouble_ptr da,  magmaDouble_ptr db,    magmaDouble_ptr dw, magmaDouble_ptr dx, magmaDouble_ptr dy,  magma_int_t *info)

{
    magma_mode_t mode = MagmaHybrid;
    magma_dinv_nl_LL_expert_gpu_shared(n, m, nl, nbatch, da, db, dw, dx, dy, info, mode);
    return *info;
}

