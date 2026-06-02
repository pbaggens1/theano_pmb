#include <iostream>
#include <math.h>
#include "magma_internal.h"
#include <cuda.h>
#include "smegma_vars.h"


/* Solve symmetric toeplitz linear system R * h = q */
/* L is length of ACF */
/* n is length of solution and rhs vectors ( h and q ) */
/* M is number of solutions (for the same R) , i.e. h and q are (n X M) */
/* also returns a, which is related to the AR coefs */


# define PMAX 150
#define MAX(a1,a2) (a1>a2 ? (a1):(a2))

/* Sizes (python ordering) :
Inputs:
    r :  (nbatch, n)
    q :  (nbatch, M, n)
Outputs:
    h :  (nbatch, M, n)
    a :  (nbatch, 2, n)
ldetR : (nbatch, )
*/
__global__
void toep_solve( int n, int M, double *r, double *h, double *q, double *ldetR) {

   int itmp,k,j,m,c,d;
   double *rp,  *qp, *hp, *ldp, *qptr, *hptr, a[PMAX*2];
   double alpha,beta;
   double tmp;

   rp = &r[threadIdx.x*n];
   qp = &q[threadIdx.x*M*n];
   hp = &h[threadIdx.x*M*n];
   ldp = &ldetR[threadIdx.x];

   for(m=0; m<M; ++m) {
       alpha = rp[0];
       *ldp = log(alpha);
       hptr=&hp[m*n];
       qptr=&qp[m*n];
       c=0; d=1;
       hptr[0] = qptr[0]/rp[0];
       a[0] = 1.0;
       for (k = 1; k <= n-1; k++) {
          a[c*n+k] = 0;
          a[d*n+0] = 1.0;
          beta = 0.0;
          for (j = 0; j <= k-1; j++) beta += rp[k-j]*a[c*n+j];
          beta /= alpha;
          for (j=1; j<=k; j++) a[d*n+j] = a[c*n+j] - beta*a[c*n+(k-j)];
          alpha *= (1 - beta*beta);
          *ldp += log(alpha);
          tmp=0;
          for (j=0; j <= k-1; j++) tmp += rp[k-j]*hptr[j];
          hptr[k] = (qptr[k]-tmp ) / alpha;
          for (j=0; j <= k-1; j++) {
             hptr[j] += a[d*n+(k-j)]*hptr[k];
          }
          itmp=c; c=d; d=itmp;
       }
   }
}

/* Sizes (python ordering) :
Inputs:
    r :  (nbatch, n)
    q :  (nbatch, M, n)
Outputs:
    h :  (nbatch, M, n)
ldetR : (nbatch, )
void toep_solve( int n, int M, double *r, double *h, double *q, double *ldetR) {
*/

extern "C" magma_int_t
magma_dtoepsolv_gpu_shared(
    magma_int_t n, magma_int_t M,
    magmaDouble_ptr dr, magmaDouble_ptr dq, 
    magmaDouble_ptr dh, 
    magmaDouble_ptr dl,
    int nbatch,  magma_int_t *info,  magma_mode_t mode)
{

    /* Local variables */
    double *dr_cuda, *dh_cuda, *dq_cuda, *dl_cuda;
    int r_size= nbatch*n*sizeof(double);
    int q_size= nbatch*n*M*sizeof(double);
    int l_size= nbatch*sizeof(double);

    *info = 0;
    if (*info != 0) {
        return *info;
    }
    
    /* allocate cuda memory */
    cudaMallocManaged(&dr_cuda, r_size);
    cudaMallocManaged(&dq_cuda, q_size);
    cudaMallocManaged(&dh_cuda, q_size);
    cudaMallocManaged(&dl_cuda, l_size);
    /* copy inputs */
    cudaMemcpy(dr_cuda , dr, r_size, cudaMemcpyHostToDevice);
    cudaMemcpy(dq_cuda , dq, q_size, cudaMemcpyHostToDevice);
    
    /* run */
    toep_solve <<<1, nbatch>>>(n, M, dr_cuda, dh_cuda, dq_cuda, dl_cuda);
    cudaDeviceSynchronize();

    /* copy outputs */
    cudaMemcpy(dh, dh_cuda , q_size, cudaMemcpyDeviceToHost);
    cudaMemcpy(dl, dl_cuda , l_size, cudaMemcpyDeviceToHost);

    /* free memory */
    cudaFree(dr_cuda); cudaFree(dq_cuda); cudaFree(dh_cuda);
    cudaFree(dl_cuda);
    
    return *info;
} /* magma_dtoepsolv_gpu_shared */

extern "C" magma_int_t
smegma_dtoep_solv( magma_int_t n, magma_int_t M, magmaDouble_ptr dr,  
magmaDouble_ptr dq,  magmaDouble_ptr dh,  
magmaDouble_ptr dl,  int nbatch,  magma_int_t *info)
{
    magma_mode_t mode = MagmaHybrid;
    magma_dtoepsolv_gpu_shared(n, M, dr, dq, dh, dl, nbatch, info, mode);
    return *info;
}


