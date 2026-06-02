#include <iostream>
#include <math.h>
#include "magma_internal.h"
#include <cuda.h>
#include "smegma_vars.h"


#define DTYPE double
#define DPTR magmaDouble_ptr 

/* Assume that r comes in dimensioned  (P+1)*bs
   Packs the variance rho into the 0-th AR parameter
*/
#define PMAX 150
__global__
void ar2rc(DTYPE*a, DTYPE *j, int P) {
   DTYPE *ap, *jp, at[PMAX], J;
   int isamp,p;
   isamp = threadIdx.x;
   ap = &a[isamp*(P+1)];
   jp = &j[isamp];
   int i;
   for (p=P; p>1; --p) {
       for (i=0; i<p; ++i) at[i]=1;
       for (i=0; i<p-1; ++i) {
           at[i+1] = (ap[i+1] - ap[p] * ap[p-i-1]) / (1-ap[p]*ap[p]);
       }
       for (i=1; i<p; ++i) ap[i] = at[i];
       if (p%2==0) {
           J = (1-ap[p]) * pow((1-ap[p]*ap[p]),-p/2);
       } else {
           J = pow((1-ap[p]*ap[p]),-(p-1)/2);
       }
       *jp += log(J);
   }
}

__global__
void rc2ar(DTYPE*a, int P) {
   DTYPE *ap,  at[PMAX],at2[PMAX];
   int isamp,k;
   isamp = threadIdx.x;
   ap = &a[isamp*(P+1)];
   int i;

   at[1]=ap[1];
   for (k=2; k<=P; ++k) {
       for (i=1; i<k; ++i) at2[i] = at[i];
       for (i=0; i<k-1; ++i) {
           at[i+1] = at2[i+1] + ap[k] * at2[k-i-1] ;
       }
       at[k]=ap[k];
   }
   for (i=1; i<=P; ++i) ap[i] = at[i];
}

extern "C" magma_int_t
magma_dar2rc_gpu_shared(
    magma_int_t p, DPTR da, DPTR dj, magma_int_t dir,  magma_int_t nbatch,  
    magma_int_t *info,  magma_mode_t mode)
{

    /* Local variables */
    DTYPE *dj_cuda, *da_cuda;
    int a_size= nbatch*(p+1)*sizeof(DTYPE);
    int j_size= nbatch*sizeof(DTYPE);
    *info = 0;
    if (*info != 0) {
        return *info;
    }
    
    cudaMallocManaged(&da_cuda, a_size);
    cudaMallocManaged(&dj_cuda, j_size);
    cudaMemcpy(da_cuda , da, a_size, cudaMemcpyHostToDevice);
    cudaMemcpy(dj_cuda , dj, j_size, cudaMemcpyHostToDevice);
    
    if(dir == 1) {
      ar2rc <<<1, (nbatch)>>>(da_cuda, dj_cuda, p);
    } else {
      rc2ar <<<1, (nbatch)>>>(da_cuda, p);
    } 

    cudaDeviceSynchronize();
    cudaMemcpy(da, da_cuda , a_size, cudaMemcpyDeviceToHost);
    cudaMemcpy(dj, dj_cuda , j_size, cudaMemcpyDeviceToHost);
    cudaFree(da_cuda);
    cudaFree(dj_cuda);
    
    *info = 0;
    return *info;
} 

extern "C" magma_int_t
smegma_dar2rc( magma_int_t p, DPTR da,  DPTR dj,  magma_int_t  dir, magma_int_t nbatch,  magma_int_t *info)
{
    magma_mode_t mode = MagmaHybrid;
    magma_dar2rc_gpu_shared(  p, da, dj, dir, nbatch,  info,  mode);
    return *info;
}


