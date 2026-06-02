#include <iostream>
#include <math.h>
#include "magma_internal.h"
#include <cuda.h>
#include "smegma_vars.h"

#define MAX(a,b) ( (a)>(b) ? (a) : (b))

#define DTYPE double
#define DPTR magmaDouble_ptr 

#define C_IDX(i,j) ((i)*n+(j))
#define MIN(a,b) ( (a)<(b) ? (a) : (b))

#define NM1_MAX 100
#define NM2_MAX 100
#define PARALLEL 2   // 0 = across batch  , 1 = across i=[0..m1], 2 =  across i=[0..m1], j=[0..m2]
#define  USE_CUBLAS 0
#define  USE_CBLAS 0
#if USE_CUBLAS
    #include "cublas_v2.h"
    #include <cuda_runtime.h>
#endif

#define NM1MAX 10
#define NM2MAX 10
#define VERYSMALL -1e34
__device__
DTYPE d_rel_attn(DTYPE *qp, DTYPE *kp, DTYPE *vp, DTYPE *yp, DTYPE *ap, DTYPE *tp, int tl, int dv, int dk, int nbhd_type, 
                   int nm1, int nm2, int m1, int m2, int i_in, int j_in) {

#if USE_CUBLAS
    cublasHandle_t handle1;
    cublasCreate(&handle1);
#endif

    int i,j,k,l,m;
    DTYPE s,tmax;
    DTYPE dksqrt=sqrt(1.0*dk);
    //DTYPE tp[NM1MAX*NM2MAX];
    int npd1=nm1/2;
    int npd2=nm2/2;
    if (nbhd_type==0) {
#if 0
         /*
                attn_logits = np.zeros((bs,tl,tl))
                for i in range(bs):
                   attn_logits[i] = np.tensordot(q[i], k[i], axes=[1,1]).reshape((tl,tl)) / dksqrt
                attn_logits = attn_logits.reshape((bs*tl,tl))
         */
#if USE_CBLAS
         /* C-BLAS implementation:
         Syntax:
         void cblas_dgemm(const enum CBLAS_ORDER Order, const enum CBLAS_TRANSPOSE TransA, const enum CBLAS_TRANSPOSE TransB,
                          const int M, const int N, const int K, const double alpha, const double *A, const int lda,
                          const double *B, const int ldb, const double beta, double *C, const int ldc);
             Order: CblasRowMajor or CblasColMajor (row- or column-major storage).
             TransA, TransB: whether to transpose (CblasTrans) or not (CblasNoTrans).
             M, N, K: matrix dimensions.
                 A is M×K (or K×M if transposed), B is K×N (or N×K if transposed), C is M×N,  alpha, beta: scalars.
             lda, ldb, ldc: leading dimensions (stride between rows/cols depending on layout).
         */
         cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,tl,tl,dk,1.0,qp,dk,kp,dk,0.0,tp,tl);
#else
         /* Straight C-implementation
         */
         for(i=0; i<tl; ++i) {
            for(j=0; j<tl; ++j) {
                for(s=k=0; k<dk; ++k) s += qp[k+dk*j] *  kp[k+dk*i];
                tp[i+tl*j]=s/dksqrt;
            }
         }
#endif

         /*
                attention = scipy.special.softmax(attn_logits,axis=1)
                attention = attention.reshape((bs,tl,tl))
         */
         for(j=0; j<tl; ++j) {
            tmax = -1e34;
            for(i=0; i<tl; ++i) tmax = MAX(tmax, tp[i+tl*j]);
            for(s=i=0; i<tl; ++i) {
                 tp[i+tl*j] = exp( tp[i+tl*j] - tmax);
                 s += tp[i+tl*j];
            }
            for(i=0; i<tl; ++i) {
                  tp[i+tl*j] /= s;
                  ap[i+tl*j] = tp[i+tl*j];
            }
         }
     
         /*
                values = np.zeros((bs,tl,dv))
                for i in range(bs):
                    values[i] = np.tensordot(attention[i], v[i], axes=[1,0]).reshape((tl,dv))
                return values,attention
         */
         for(j=0; j<tl; ++j) {
            tmax = -1e34;
            for(k=0; k<dv; ++k) {
                s=0;
                for(i=0; i<tl; ++i) s +=  tp[i+j*tl] * vp[k+i*dv];
                yp[k+j*dv] = s;
            }
         }
#endif
     } else if (nbhd_type==1) {
         /* nbhd_type > 0 */
         DTYPE *qt, *kpp, *vpp;
         int kmin, kmax, lmin, lmax, imin, imax, jmin, jmax;
         /*
              kpad[npd1:npd1+m1,npd2:npd2+m2,:]=k[ibatch].reshape((m1,m2,dk))
              vpad[npd1:npd1+m1,npd2:npd2+m2,:]=v[ibatch].reshape((m1,m2,dv))
         */

         if(i_in == -1) {
             imin=0; imax=m1; 
         } else {
             imin=i_in; imax=i_in+1; 
         }
         if(j_in == -1) {
             jmin=0; jmax=m2; 
         } else {
             jmin=j_in; jmax=j_in+1; 
         }
         for(i=imin; i<imax; ++i) {
             kmin = MAX(0,npd1-i);
             kmax = MIN(nm1,m1+npd1-i);
             for(j=jmin; j<jmax; ++j) {
                     lmin = MAX(0,npd2-j);
                     lmax = MIN(nm2,m2+npd2-j);
                     /*
                     qt = q[ibatch,i,j,:].reshape((dk,))
                     kt = kpad[i:i+nm1,j:j+nm2,:].reshape((nm1*nm2,dk))
                     at = np.dot(kt, qt).reshape((nm1*nm2,)) / dksqrt
                     */
                     for(k=0; k<nm1*nm2; ++k) tp[k]=0;
                     qt = qp+dk*(j+m2*i);
                     for(k=kmin; k<kmax; ++k) {
                         #if USE_CUBLAS
                             int L=lmax-lmin;
                             kpp = kp + ((i-npd1+k)*m2+(j-npd2+lmin))*dk;
                             DTYPE alpha=1.0/dksqrt, beta=0.0;
                             cublasDgemv(handle1, CUBLAS_OP_T,dk,L,&alpha,kpp,dk,qt,1,&beta,&tp[nm2*k+lmin],1);
                             //CUBLAS_OP_N or CUBLAS_OP_T
                         #elif USE_CBLAS
                             int L=lmax-lmin;
                             kpp = kp + ((i-npd1+k)*m2+(j-npd2+lmin))*dk;
                             cblas_dgemv(CblasColMajor,CblasTrans,dk,L,1.0/dksqrt,kpp,dk,qt,1,0.0,&tp[nm2*k+lmin],1);
                          #else
                              for(l=lmin; l<lmax; ++l) {
                                  kpp = kp + ((i-npd1+k)*m2+(j-npd2+l))*dk;
                                  for(s=m=0; m<dk; ++m) s += kpp[m] * qt[m];
                                  tp[l+nm2*k]=s/dksqrt;
                              }
                          #endif
                     }
 

                 

                     /*
                     at = scipy.special.softmax(at,axis=0)
                     attention[ibatch,i,j,:,:] = at.reshape((nm1,nm2))
                     */
                     tmax = -1e34;
                     for(k=0; k<nm1*nm2; ++k) tmax = MAX(tmax, tp[k]);
                     for(s=k=0; k<nm1*nm2; ++k) {
                             tp[k] = exp(tp[k] - tmax);
                             //tp[k] = __expf(tp[k] - tmax);
                             s += tp[k];
                     }
                     for(k=0; k<nm1*nm2; ++k) {
                              tp[k] /= s;
                              ap[(i*m2+j)*(nm1*nm2)+k] = tp[k];
                     }

                     /*
                     vt = vpad[i:i+nm1,j:j+nm2,:].reshape((nm1,nm2,dv))
                     values[ibatch,i,j,:]  =  np.dot(at, vt.reshape((nm1*nm2,dv)))
                     */
                     for(m=0; m<dv; ++m) {
                        s=0;
                        for(k=kmin; k<kmax; ++k) {
                           #if USE_CUBLAS
                             int L=lmax-lmin;
                             DTYPE result;
                             vpp = &vp[ ((i-npd1+k)*m2+j-npd2+lmin)*dv +m];
                             cublasDdot(handle1, L, vpp, dv, &tp[k*nm2+lmin], 1, &result); 
                             s+=result;
                             //CUBLAS_OP_N or CUBLAS_OP_T
                           #elif USE_CBLAS
                              int L=lmax-lmin;
                              vpp = &vp[ ((i-npd1+k)*m2+j-npd2+lmin)*dv +m];
                              s += cblas_ddot(L, vpp, dv, &tp[k*nm2+lmin], 1); 
                           #else
                              for(l=lmin; l<lmax; ++l) {
                                 vpp = &vp[ ((i-npd1+k)*m2+j-npd2+l)*dv ];
                                 s +=  tp[(k*nm2+l)] * vpp[m];
                              }
                           #endif
                        }
                        yp[(i*m2+j)*dv+m] = s;
                     }
             }  /* j */
          }   /* i */
     } else if (nbhd_type==2) {
         DTYPE *qt, *kpp, *vpp;
         int kmin, kmax, lmin, lmax, imin, imax, jmin, jmax, lmax2;
         int attn_len = npd1*nm2 + npd2 +1;
         if(i_in == -1) {
             imin=0; imax=m1;
         } else {
             imin=i_in; imax=i_in+1;
         }
         if(j_in == -1) {
             jmin=0; jmax=m2;
         } else {
             jmin=j_in; jmax=j_in+1;
         }
         for(i=imin; i<imax; ++i) {
             kmin = MAX(0,npd1-i);
             kmax = MIN(npd1+1,m1+npd1-i);
             for(j=jmin; j<jmax; ++j) {
                     /* these are the limits on the attention region */
                     lmin = MAX(0,npd2-j);
                     lmax = MIN(nm2,m2+npd2-j);
                     for(k=0; k<attn_len; ++k) tp[k]= VERYSMALL;
                     /*
                     qt = q[ibatch,i,j,:].reshape((dk,))
                     kt = kpad[i:i+nm1,j:j+nm2,:].reshape((nm1*nm2,dk))
                     at = np.dot(kt, qt).reshape((nm1*nm2,)) / dksqrt
                     */
                     qt = qp+dk*(j+m2*i);
                     for(k=kmin; k<kmax; ++k) {
                          #if USE_CBLAS
                             int L=lmax-lmin;
                             kpp = kp + ((i-npd1+k)*m2+(j-npd2+lmin))*dk;
                             cblas_dgemv(CblasColMajor,CblasTrans,dk,L,1.0/dksqrt,kpp,dk,qt,1,0.0,&tp[nm2*k+lmin],1);
                          #else
                              lmax2=lmax;
                              if(k==npd1) lmax2 = MIN(lmax,npd2+1); 
                              for(l=lmin; l<lmax2; ++l) {
                                   kpp = kp + ((i-npd1+k)*m2+(j-npd2+l))*dk;
                                   for(s=m=0; m<dk; ++m) s += kpp[m] * qt[m];
                                   tp[l+nm2*k]=s/dksqrt;
                              }
                          #endif
                     }
                    /*
                     at = scipy.special.softmax(at,axis=0)
                     attention[ibatch,i,j,:,:] = at.reshape((nm1,nm2))
                     */
                     tmax = VERYSMALL;
                     for(k=0; k<attn_len; ++k) tmax = MAX(tmax, tp[k]);
                     for(s=k=0; k<attn_len; ++k) {
                             tp[k] = exp(tp[k] - tmax);
                             s += tp[k];
                     }
                     for(k=0; k<attn_len; ++k) {
                              tp[k] /= s;
                              ap[(i*m2+j)*(nm1*nm2)+k] = tp[k];
                     }
                  
                     /*
                     vt = vpad[i:i+nm1,j:j+nm2,:].reshape((nm1,nm2,dv))
                     values[ibatch,i,j,:]  =  np.dot(at, vt.reshape((nm1*nm2,dv)))
                     */
                     for(m=0; m<dv; ++m) {
                        s=0;
                        for(k=kmin; k<kmax; ++k) {
                           #if USE_CBLAS
                              int L=lmax-lmin;
                              vpp = &vp[ ((i-npd1+k)*m2+j-npd2+lmin)*dv +m];
                              s += cblas_ddot(L, vpp, dv, &tp[k*nm2+lmin], 1); 
                           #else
                              lmax2=lmax;
                              if(k==npd1) lmax2 = MIN(lmax,npd2+1); 
                              for(l=lmin; l<lmax2; ++l) {
                                 vpp = &vp[ ((i-npd1+k)*m2+j-npd2+l)*dv ];
                                 s +=  tp[(k*nm2+l)] * vpp[m];
                              }
                           #endif
                        }
                        yp[(i*m2+j)*dv+m] = s;
                     }
            }
         }
     } /* nbhd_type */

#if USE_CUBLAS
    cublasDestroy(handle1);
#endif
}


#if PARALLEL==2
__global__ __launch_bounds__(1024, 4)
#elif PARALLEL==1
__global__ __launch_bounds__(32, 4)
#else
__global__
#endif
void drel_attn_perform( int nbatch, int nbhd_type, int m1, int m2, int nm1, int nm2, 
       int dk, int dv, DTYPE *qptr,  DTYPE *kptr,  DTYPE *vptr,  DTYPE *yptr,  DTYPE *aptr,  
        DTYPE *temp_ptr, int *fail)  {
    DTYPE *qp, *kp, *vp, *yp, *ap, *tp;
    int  tl=m1*m2;

    #if PARALLEL==2
       int ibatch = blockIdx.x;   // 0, 1, 2, 3
       int i_in = threadIdx.x/m2;
       int j_in = threadIdx.x-i_in*m2;
    #elif PARALLEL==1
       int ibatch = blockIdx.x;   // 0, 1, 2, 3
       int i_in = threadIdx.x;
       int j_in = -1;
    #else
       int ibatch = threadIdx.x;
    #endif


    qp = &qptr[ibatch*m1*m2*dk];
    kp = &kptr[ibatch*m1*m2*dk];
    vp = &vptr[ibatch*m1*m2*dv];
    yp = &yptr[ibatch*m1*m2*dv];
    ap = &aptr[ibatch*m1*m2*nm1*nm2];
    #if PARALLEL==2
       tp = &temp_ptr[ibatch*m1*m2*nm1*nm2+i_in*m2*nm1*nm2+j_in*nm1*nm2];
    #elif PARALLEL==1
       tp = &temp_ptr[ibatch*m1*nm1*nm2+i_in*nm1*nm2];
    #else
       tp = &temp_ptr[ibatch*nm1*nm2];
    #endif
    /* this function plain-C 
    */
    //if(ibatch==0) printf("drel_attn: core %d, typ=%d\n",ibatch,nbhd_type);
    #if PARALLEL==0 
       d_rel_attn(qp, kp, vp, yp, ap, tp, tl, dv, dk, nbhd_type, nm1, nm2, m1, m2, -1, -1);
    #else
       d_rel_attn(qp, kp, vp, yp, ap, tp, tl, dv, dk, nbhd_type, nm1, nm2, m1, m2, i_in, j_in);
    #endif
    // if(ibatch==0) printf("done\n");

   return;
}

extern "C" magma_int_t
smegma_drel_attn_gpu( magma_int_t nbatch, magma_int_t nbhd_type, magma_int_t m1, magma_int_t m2, magma_int_t nm1, magma_int_t nm2, 
       magma_int_t dk, magma_int_t dv, DPTR qptr,  DPTR kptr,  DPTR vptr,  DPTR yptr,  DPTR aptr,  magma_int_t *info)
{

    /* Local variables */
    DTYPE *qptr_cuda, *kptr_cuda, *vptr_cuda, *yptr_cuda, *aptr_cuda;
    int fail=0, qsize= nbatch*m1*m2*dk*sizeof(DTYPE), ksize= nbatch*m1*m2*dk*sizeof(DTYPE), vsize= nbatch*m1*m2*dv*sizeof(DTYPE), 
                 ysize= nbatch*m1*m2*dv*sizeof(DTYPE), asize= nbatch*m1*m2*nm1*nm2*sizeof(DTYPE);
    DTYPE *tempptr_cuda;
    #if PARALLEL==2
       int temp_size = nbatch*m1*m2*nm1*nm2*sizeof(DTYPE);
    #elif PARALLEL==1
       int temp_size = nbatch*m1*nm1*nm2*sizeof(DTYPE);
    #else
       int temp_size = nbatch*nm1*nm2*sizeof(DTYPE);
    #endif
    *info = 0;

    /* various argument checks 
    if (n < 0) {
        *info = -2;
    } 
    */
    if (*info != 0) {
        return *info;
    }
    
    /* allocate GPU memory */
    cudaMallocManaged(&qptr_cuda, qsize); 
    cudaMallocManaged(&kptr_cuda, ksize); 
    cudaMallocManaged(&vptr_cuda, vsize); 
    cudaMallocManaged(&yptr_cuda, ysize); 
    cudaMallocManaged(&aptr_cuda, asize); 
    cudaMallocManaged(&tempptr_cuda, temp_size); 


    /* copy inputs to GPU */
    cudaMemcpy(qptr_cuda , qptr, qsize, cudaMemcpyHostToDevice);
    cudaMemcpy(kptr_cuda , kptr, ksize, cudaMemcpyHostToDevice);
    cudaMemcpy(vptr_cuda , vptr, vsize, cudaMemcpyHostToDevice);
    
/*  perform */
    #if PARALLEL==2
      int threadsPerBlock = m1*m2;
      int numBlocks = nbatch;
    #elif PARALLEL==1
      int threadsPerBlock = m1;
      int numBlocks = nbatch;
    #else
      int threadsPerBlock = nbatch;
      int numBlocks = 1;
    #endif


    drel_attn_perform<<<numBlocks, threadsPerBlock>>>(nbatch, nbhd_type, m1, m2, nm1, nm2, dk, dv, qptr_cuda, 
                           kptr_cuda, vptr_cuda, yptr_cuda, aptr_cuda, tempptr_cuda, &fail);
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("drel_attn: CUDA error: %s\n", cudaGetErrorString(err));
    }

    /* copy outputs to CPU */
    cudaMemcpy(yptr, yptr_cuda , ysize, cudaMemcpyDeviceToHost);
    cudaMemcpy(aptr, aptr_cuda , asize, cudaMemcpyDeviceToHost);

    /* free cuda memory */
    cudaFree(tempptr_cuda); 
    cudaFree(aptr_cuda); 
    cudaFree(yptr_cuda); 
    cudaFree(vptr_cuda); 
    cudaFree(kptr_cuda); 
    cudaFree(qptr_cuda); 

    *info = fail;
    return *info;
} 

extern "C" magma_int_t
       smegma_drel_attn( magma_int_t nbatch, magma_int_t nbhd_type, magma_int_t m1, magma_int_t m2, magma_int_t nm1, magma_int_t nm2, 
       magma_int_t dk, magma_int_t dv, DPTR qptr,  DPTR kptr,  DPTR vptr,  DPTR yptr,  DPTR aptr,  magma_int_t *info)
{
    smegma_drel_attn_gpu(nbatch, nbhd_type, m1, m2, nm1, nm2, dk, dv, qptr, kptr, vptr, yptr, aptr, info );
    return *info;
}


