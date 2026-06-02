#include <iostream>
#include <math.h>
#include "magma_internal.h"
#include <cuda.h>
#include "smegma_vars.h"


#define DTYPE double
#define DPTR magmaDouble_ptr 

/* Assume that r comes in dimensioned  (P+1)*bs
   Packs the varoance rho into the 0-th AR parameter
*/
#define PMAX 150
#define MAX_DIM (PMAX+1)

__device__
void levdown( DTYPE *anxt, int p, DTYPE enxt, DTYPE *acur, DTYPE *ecur ) {

    int i;
    DTYPE knxt;
    /*
    input  anxt: p+1.by.1
    input  enxt: 1.by.1
    output acur: p.by.1
    output ecur: 1.by.1
    */

    /* % Extract the k+1'th reflection coefficient
    */
    knxt = anxt[p];
    //if (knxt == 1.0) oops("knxt==1");

    /*  A Matrix formulation from Stoica is used to avoid looping
    acur = (anxt(1:end-1)-knxt*conj(anxt(end-1:-1:1)))/(1-abs(knxt)^2);
    */
    acur[0]=1;
    for(i=0; i<p-1; ++i) acur[i+1] = (anxt[i+1]-knxt*anxt[p-1-i])/(1-knxt*knxt);

    *ecur = enxt/(1-knxt*knxt);
}

__global__
void rlevinson(DTYPE *R, DTYPE*a, int p) {

/*
    input a:      p+1.by.1
    input efinal: 1.by.1
    output R:     p+1.by.1
*/

    DTYPE *ap, *rp;
    int isamp;
    isamp = threadIdx.x;
    ap = &a[isamp*(p+1)];
    rp = &R[isamp*(p+1)];

    DTYPE U[(MAX_DIM+1)*(MAX_DIM+1)];
    DTYPE e[MAX_DIM], efinal, e0;
    DTYPE atmp[MAX_DIM],sum;
    DTYPE kr[MAX_DIM];
    int i,k,j,p1;

    p1=p+1;

    // first copy r to a
    for(j=0; j<p1; ++j) ap[j]=rp[j];

    for(j=0; j<p1*p1; ++j) U[j]=0;
    efinal = ap[0];
    ap[0]=1.0;

    /* U(:,p) = conj(a(end:-1:1)); % Prediction coefficients of order p
    */
    for(i=0; i<p1; ++i) U[i+p1*(p1-1)] = ap[p1-1-i];

    /* % Initialize the step down
      e(p) = efinal;
    */
    e[p-1]=efinal;

    /* Step down
    for k=p-1:-1:1
       [a,e(k)] = levdown(a,e(k+1));
       U(:,k+1) = [conj(a(end:-1:1).');zeros(p-k,1)];
    end
    */
    for(k=p-1; k>=1; --k) {
        levdown(ap,k+1,e[k],atmp,&e[k-1]);
        for(i=0; i<=k; ++i) ap[i] = atmp[i];
        for(i=0; i<=k; ++i) U[i+p1*k] = ap[k-i];
    }

    e0 = e[0]/(1-fabs(ap[1]*ap[1]));
    U[0] = 1;

/*
    for(i=0; i<=p; ++i) {
     for(j=0; j<=p; ++j) {
       printf("%f ",U[i+j*p1]);
     }
     printf("\n");
    }
*/

    for(i=0; i<p1-1; ++i) kr[i] = U[(1+i)*p1];

    //r0 = e0; 
    rp[0] = e0;
    rp[1] = -U[p1]*rp[0];
    for (k=2; k<=p; ++k) {
       for (sum=0,i=k-2;  i>=0; --i) sum -= U[i + p1*(k-1)] *  rp[i+1];
       rp[k] = sum - kr[k-1] * e[k-2];
    }
    // output must be moved to a
    for(j=0; j<p1; ++j) ap[j]=rp[j];

}

__global__
void levinson(DTYPE *r, DTYPE*a, DTYPE *j, int p) {
   DTYPE *ap, *rp;
   int isamp;
   isamp = threadIdx.x;
   ap = &a[isamp*(p+1)];
   rp = &r[isamp*(p+1)];
   DTYPE b,sum,aa[PMAX][PMAX], rho[PMAX];
   int i,idx;

   //for(i=0; i<p+1; ++i) ap[i]=rp[i];
   //return;

   aa[0][0] = -rp[1]/rp[0];
   rho[0]=rp[0];
   rho[1]=(1.0-aa[0][0]*aa[0][0])*rp[0];
   ap[1]=aa[0][0];
   for(i=1; i<p; ++i) {
        for(sum=idx=0; idx<i; ++idx) sum += rp[i-idx] * aa[idx][i-1];
        b = - rp[i+1] - sum;
        aa[i][i]=b/rho[i];
        for(idx=0; idx<i; ++idx)  {
             aa[idx][i]=aa[idx][i-1]+aa[i][i]*aa[i-idx-1][i-1];
        }
        rho[i+1]=(1.0-aa[i][i]*aa[i][i])*rho[i];
   }
   for(i=1; i<=p; ++i) ap[i]=aa[i-1][p-1];
   ap[0]=rho[p];
}

extern "C" magma_int_t
magma_dlev_gpu_shared(
    magma_int_t p, DPTR dr, DPTR dj, magma_int_t dir, magma_int_t nbatch,  
    magma_int_t *info,  magma_mode_t mode)
{

    /* Local variables */
    DTYPE *dr_cuda, *da_cuda, *dj_cuda;
    int array_size= nbatch*(p+1)*sizeof(DTYPE);
    int j_size= nbatch*sizeof(DTYPE);
    *info = 0;
    if (*info != 0) {
        return *info;
    }
    
    cudaMallocManaged(&dr_cuda, array_size);
    cudaMallocManaged(&da_cuda, array_size);
    cudaMallocManaged(&dj_cuda, j_size);
    cudaMemcpy(dr_cuda , dr, array_size, cudaMemcpyHostToDevice);
    cudaMemcpy(dj_cuda , dj, j_size, cudaMemcpyHostToDevice);
    
    if(dir == 1) {
        levinson <<<1, (nbatch)>>>(dr_cuda, da_cuda, dj_cuda, p);
    } else {
        rlevinson <<<1, (nbatch)>>>(dr_cuda, da_cuda, p);
    }

    cudaDeviceSynchronize();
    cudaMemcpy(dr, da_cuda , array_size, cudaMemcpyDeviceToHost);
    cudaMemcpy(dj, dj_cuda , j_size, cudaMemcpyDeviceToHost);

    cudaFree(dr_cuda);
    cudaFree(da_cuda);
    cudaFree(dj_cuda);
    
    *info = 0;
    return *info;
} 

extern "C" magma_int_t
smegma_dlevinson( magma_int_t p, DPTR dr,  DPTR dj,  magma_int_t  dir, magma_int_t nbatch,  magma_int_t *info)
{
    magma_mode_t mode = MagmaHybrid;
    magma_dlev_gpu_shared(  p, dr, dj, dir, nbatch,  info,  mode);
    return *info;
}


