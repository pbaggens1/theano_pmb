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

#define PARALLEL 2   // 0 = across batch  , 1 = across i=[0..m1], 2 =  across i=[0..m1], j=[0..m2]
#define  USE_CUBLAS 0
#define  USE_CBLAS 0
#if USE_CUBLAS
    #include "cublas_v2.h"
    #include <cuda_runtime.h>
#endif

#define M1MAX 32
#define M2MAX 32
#define NM1MAX 10
#define NM2MAX 10

__device__
DTYPE d_rel_attn_lop(DTYPE *qp, DTYPE *kp, DTYPE *vp, 
       DTYPE *ap, DTYPE *ybp, DTYPE *qbp, DTYPE *kbp, DTYPE *vbp, int tl, int dv, int dk, int nbhd_type, int m1, int m2,
             int nm1, int nm2, DTYPE *abpadp,  DTYPE *tp, int ipart, int i_in, int j_in) {
#if USE_CUBLAS
    cublasHandle_t handle1;
    cublasCreate(&handle1);
#endif

 
    int i,j,k,l,m,kmin,kmax,lmin,lmax;
    int npd1=nm1/2;
    int npd2=nm2/2;
    DTYPE s;
    DTYPE dksqrt=sqrt(1.0*dk);
    //DTYPE abpadp[NM1MAX*NM2MAX];
    //DTYPE tp[NM1MAX*NM2MAX];

    //memset(kbp, 0, m1*m2*dk*sizeof(DTYPE));
    //memset(kbp+i_in*m2*dk, 0, m2*dk*sizeof(DTYPE));

    /* only for nbhd_type > 0 */

    int imin,imax,jmin,jmax;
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


    if (ipart==-1 || ipart==0) {
     for(i=imin; i<imax; ++i) {
       /* do first part  for just i = i_in */
       int kmin2, kmax2, lmin2, lmax2;
       kmin = MAX(0,npd1-i);
       if (nbhd_type ==2) {
            kmax = MIN(npd1+1,m1+npd1-i);
       } else {
            kmax = MIN(nm1,m1+npd1-i);  
       } 
       for(j=jmin; j<jmax; ++j) {
           lmin = MAX(0,npd2-j);
           lmax = MIN(nm2,m2+npd2-j);

           /*
            ybt = y_barpad[i:i+nm1,j:j+nm2,:].reshape((nm1,nm2,dv))
            st = attention[ibatch,i,j,:,:].reshape((nm1*nm2,))
            vbt  = st.reshape((nm1*nm2,1)) * ybt.reshape((nm1*nm2,dv)).reshape((nm1*nm2,dv))
            v_barpad[i:i+nm1,j:j+nm2,:] += vbt.reshape((nm1,nm2,dv))
           */
           /* turned inside out */
           lmax2 = MIN(nm2,j+npd2+1);
           lmin2 = MAX(0,j+npd2+1-m2);
           for(l=lmin2; l<lmax2; ++l) {
                if (nbhd_type ==2) {
                     kmax2=MIN(i+npd1+1,npd1+1);
                } else {
                     kmax2=MIN(i+npd1+1,nm1);
                } 
                kmin2=MAX(0, i+npd1-m1+1);
                for(m=0; m<dv; ++m) {
                    for(k=kmin2; k<kmax2; ++k) {
                        vbp[(i*m2+j)*dv + m] += ap[((i+npd1-k)*m2+j+npd2-l)*nm1*nm2+k*nm2+l] * \
                        ybp[((i+npd1-k)*m2+(j+npd2-l))*dv + m];
                    }
                }
           }

           /*
           ybt = y_barpad[i+npd1,j+npd2,:].reshape((dv,))
           vt = vpad[i:i+nm1,j:j+nm2,:].reshape((nm1,nm2,dv))
           s_bar  =  np.dot( ybt, vt.reshape((nm1*nm2,dv)).T).reshape((nm1*nm2,))
           */
           for(k=0; k<nm1*nm2;++k) tp[k]=0;
           for(k=kmin; k<kmax; ++k) {
              for(l=lmin; l<lmax; ++l) {
                    #if USE_CUBLAS
                       cublasDdot(handle1,dv, &vp[((i-npd1+k)*m2+(j-npd2+l))*dv], 1, &ybp[((i-npd1+k)*m2+(j-npd2+l))*dv], 1,&tp[l+k*nm2]); 
                    #elif USE_CBLAS
                       tp[l+k*nm2]=cblas_ddot(dv, &vp[((i-npd1+k)*m2+(j-npd2+l))*dv], 1, &ybp[((i-npd1+k)*m2+(j-npd2+l))*dv], 1); 
                    #else
                       for(s=m=0; m<dv; ++m) {
                              s+=  ybp[(i*m2+j)*dv + m] * vp[((i-npd1+k)*m2+(j-npd2+l))*dv + m];
                       }
                       tp[l+k*nm2]=s;
                    #endif
              }
           }


           /*
           st = attention[ibatch,i,j,:,:].reshape((nm1*nm2,))
           abt = np.dot( s_bar, (np.diag(st)-np.outer(st,st))).reshape((nm1,nm2,))
           a_barpad[i+npd1,j+npd2,i:i+nm1,j:j+nm2] = abt
           */
           int ntot;
           if (nbhd_type ==1) {
                ntot = nm1*nm2;
           } else {
                ntot = (npd1+1)*nm2;
           } 
           for(k=0; k<ntot; ++k) {
                /* here's the diagonal part */
                abpadp[(j+i*m2)*nm1*nm2 + k]  = tp[k] * ap[(j+i*m2)*nm1*nm2+k];
                #if USE_CUBLAS
                   /* here's the outer product  part */
                   DTYPE res;
                   cublasDdot(handle1, nm1*nm2, &ap[(j+i*m2)*nm1*nm2], 1, tp, 1, &res); 
                   abpadp[(j+i*m2)*nm1*nm2+k] -= ap[(j+i*m2)*nm1*nm2+k] * res;
                #elif USE_CBLAS
                   /* here's the outer product  part */
                   abpadp[(j+i*m2)*nm1*nm2+k] -= ap[(j+i*m2)*nm1*nm2+k] * cblas_ddot(nm1*nm2, &ap[(j+i*m2)*nm1*nm2], 1, tp, 1); 
                #else
                   /* here's the outer product  part */
                   for(m=0; m<ntot; ++m) {
                        abpadp[(j+i*m2)*nm1*nm2+k] -= tp[m] * ap[(j+i*m2)*nm1*nm2+m] * ap[(j+i*m2)*nm1*nm2+k];
                   }
                #endif
           }

           /*
           abt2 = a_barpad[i+npd1,j+npd2,:,:].reshape((nm1,nm2))
           kt = kpad[i:i+nm1,j:j+nm2,:].reshape((nm1,nm2,dk))
           qbt = np.dot( abt2.reshape((nm1*nm2,)), kt.reshape((nm1*nm2,dk)))/dksqrt
           q_bar[ibatch,i,j,:] =  qbt
           */
           for(m=0; m<dk; ++m) {
              s=0;
              for(k=kmin; k<kmax; ++k) {
                #if USE_CUBLAS
                   DTYPE res;
                   cublasDdot(handle1, lmax-lmin, &abpadp[(j+i*m2)*nm1*nm2+k*nm2+lmin], 1, &kp[((i-npd1+k)*m2+(j-npd2+lmin))*dk + m], dk, &res);
                #elif USE_CBLAS
                   s +=  cblas_ddot(lmax-lmin, &abpadp[(j+i*m2)*nm1*nm2+k*nm2+lmin], 1, &kp[((i-npd1+k)*m2+(j-npd2+lmin))*dk + m], dk); 
                #else
                   for(l=lmin; l<lmax; ++l) {
                      s += abpadp[(j+i*m2)*nm1*nm2+k*nm2+l] * kp[((i-npd1+k)*m2+(j-npd2+l))*dk + m];
                   }
                #endif
              }
              qbp[j*dk+i*m2*dk+m] = s/dksqrt;
           }
       } // for(j=
    } // for(i=
    } // if (ipart
    if (ipart==-1 || ipart==1) {
    /* turned inside out  */
    for(i=imin; i<imax; ++i) {
       kmin = MAX(0,i+npd1-m1+1);
       if (nbhd_type ==2) {
             kmax = MIN(npd1+1,i+npd1+1);
       } else {
             kmax = MIN(nm1,i+npd1+1);
       } 

       for(j=jmin; j<jmax; ++j) {
           lmin = MAX(0,j+npd2-m2+1);
           lmax = MIN(nm2,j+npd2+1);
           for(k=kmin; k<kmax; ++k) {
              #if USE_CUBLAS
                 DTYPE *qpp = &qp[((i+npd1-k)*m2+(j+npd2+1-lmax))*dk];
                 DTYPE *atp = &abpadp[(j+npd2+(1-lmax)+(i+npd1-k)*m2)*nm1*nm2-(1-lmax)+k*nm2];
                 DTYPE alpha=1.0/dksqrt;
                 DTYPE beta=1.0;
                 cublasDgemv(handle1, CUBLAS_OP_N,dk,lmax-lmin,&alpha,qpp,dk,atp,nm1*nm2-1,&beta,&kbp[j*dk+i*m2*dk],1);
                 //CUBLAS_OP_N or CUBLAS_OP_T
              #elif USE_CBLAS
                 /*  kbp          +=       qp     *     abpadp 
                     (dk,1)                (dk,L)        L,1             
                 */
                 DTYPE *qpp = &qp[((i+npd1-k)*m2+(j+npd2+1-lmax))*dk];
                 DTYPE *atp = &abpadp[(j+npd2+(1-lmax)+(i+npd1-k)*m2)*nm1*nm2-(1-lmax)+k*nm2];
                 cblas_dgemv(CblasColMajor,CblasNoTrans,dk,lmax-lmin,1.0/dksqrt,qpp,dk,atp,nm1*nm2-1,1.0,&kbp[j*dk+i*m2*dk],1);
              #else
                 for(l=lmin; l<lmax; ++l) {
                    for(m=0; m<dk; ++m) {
                       s = abpadp[(j+npd2-l+(i+npd1-k)*m2)*nm1*nm2+l+k*nm2] * qp[((i+npd1-k)*m2+(j+npd2-l))*dk + m];
                       kbp[j*dk+i*m2*dk+m] += s/dksqrt;
                    }
                 }
              #endif
           }
       }
    }


    }
#if USE_CUBLAS
    cublasDestroy(handle1);
#endif
}

//extern __shared__ float scratch[];

#if PARALLEL==2
__global__ __launch_bounds__(1024, 4)
#elif PARALLEL==1
__global__ __launch_bounds__(64, 4)
#else
__global__
#endif
void drel_attn_lop_perform( int nbatch, int nbhd_type, int m1, int m2, int nm1, int nm2, 
       int dk, int dv, DTYPE *qptr,  DTYPE *kptr,  DTYPE *vptr,  DTYPE *sptr,  DTYPE *ybptr,  
DTYPE *qbptr,  DTYPE *kbptr,  DTYPE *vbptr, DTYPE *apadptr, DTYPE *tmpptr, int *fail)  {

    DTYPE *qp, *kp, *vp, *sp, *ybp, *qbp, *kbp, *vbp, *app, *tp;
    int tl=m1*m2;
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
       int i_in, j_in = -1;
    #endif


    //printf("drel_attn_lop: block %d, core=%d\n", blockIdx.x, threadIdx.x);

    qp  = &qptr[ibatch*m1*m2*dk];
    kp  = &kptr[ibatch*m1*m2*dk];
    vp  = &vptr[ibatch*m1*m2*dv];
    ybp = &ybptr[ibatch*m1*m2*dv];
    sp  = &sptr[ibatch*m1*m2*nm1*nm2];
    qbp = &qbptr[ibatch*m1*m2*dk];
    kbp = &kbptr[ibatch*m1*m2*dk];
    vbp = &vbptr[ibatch*m1*m2*dv];
    app = &apadptr[ibatch*m1*m2*nm1*nm2];
    #if PARALLEL==2
       tp = &tmpptr[ibatch*m1*m2*nm1*nm2+i_in*m2*nm1*nm2+j_in*nm1*nm2];
    #elif PARALLEL==1
       tp = &tmpptr[ibatch*m1*nm1*nm2+i_in*nm1*nm2];
    #else
       tp = &tmpptr[ibatch*nm1*nm2];
    #endif

    /* this function plain-C 
    */
    //if(ibatch==0 && i_in==0 && j_in==0) printf("drel_attn_lop: core %d, typ=%d\n",ibatch,nbhd_type);
    
    #if PARALLEL==0
        memset(&kbptr[ibatch*m1*m2*dk], 0, m1*m2*dk*sizeof(DTYPE));
        memset(&vbptr[ibatch*m1*m2*dv], 0, m1*m2*dv*sizeof(DTYPE));
        d_rel_attn_lop(qp, kp, vp, sp, ybp, qbp, kbp, vbp, tl, dv, dk, nbhd_type, m1, m2, nm1, nm2, app, tp, -1, -1, -1);
    #else
        #if PARALLEL==2
           memset(&kbptr[(ibatch*m1*m2+i_in*m2+j_in)*dk], 0, dk*sizeof(DTYPE));
           memset(&vbptr[(ibatch*m1*m2+i_in*m2+j_in)*dv], 0, dv*sizeof(DTYPE));
        #else
           memset(&kbptr[(ibatch*m1*m2+i_in*m2)*dk], 0, m2*dk*sizeof(DTYPE));
           memset(&vbptr[(ibatch*m1*m2+i_in*m2)*dv], 0, m2*dv*sizeof(DTYPE));
        #endif
        d_rel_attn_lop(qp, kp, vp, sp, ybp, qbp, kbp, vbp, tl, dv, dk, nbhd_type, m1, m2, nm1, nm2, app, tp, 0, i_in, j_in);
        __syncthreads(); // only needed if threads later read each other’s data
        d_rel_attn_lop(qp, kp, vp, sp, ybp, qbp, kbp, vbp, tl, dv, dk, nbhd_type, m1, m2, nm1, nm2, app, tp, 1, i_in, j_in);
    #endif

    //if(ibatch==0) printf("done\n");

   return;
}

//magma_int_t
//smegma_drel_attn_lop( magma_int_t nbatch, magma_int_t nbhd_type, magma_int_t m1,
//     magma_int_t m2, magma_int_t nm1, magma_int_t nm2, magma_int_t dk, magma_int_t dv, magmaDouble_ptr qptr,
//     magmaDouble_ptr kptr,  magmaDouble_ptr vptr,  magmaDouble_ptr sptr,  magmaDouble_ptr ybptr,
//        magmaDouble_ptr qbptr,  magmaDouble_ptr kbptr, magmaDouble_ptr vbptr, magma_int_t *info);

extern "C" magma_int_t
smegma_drel_attn_lop_gpu( magma_int_t nbatch, magma_int_t nbhd_type, magma_int_t m1, magma_int_t m2, magma_int_t nm1, 
        magma_int_t nm2, magma_int_t dk, magma_int_t dv, DPTR qptr,  DPTR kptr,  DPTR vptr,  
        DPTR sptr,  DPTR ybptr,   DPTR qbptr,  DPTR kbptr,  DPTR vbptr, magma_int_t *info)
{

    /* Local variables */
    DTYPE *qptr_cuda, *kptr_cuda, *vptr_cuda, *sptr_cuda, *ybptr_cuda;
    int fail=0, qsize= nbatch*m1*m2*dk*sizeof(DTYPE), ksize= nbatch*m1*m2*dk*sizeof(DTYPE);
    //int npd1=nm1/2, npd2=nm2/2;
    int vsize= nbatch*m1*m2*dv*sizeof(DTYPE);
    int ssize= nbatch*m1*m2*nm1*nm2*sizeof(DTYPE);
    int apadsize = nbatch * m1*m2*nm1*nm2*sizeof(DTYPE);
    #if PARALLEL==2
        int tmpsize = nbatch * m1*m2*nm1*nm2*sizeof(DTYPE);
    #elif PARALLEL==1
        int tmpsize = nbatch * m1*nm1*nm2*sizeof(DTYPE);
    #else
        int tmpsize = nbatch * nm1*nm2*sizeof(DTYPE);
    #endif
    DTYPE *qbptr_cuda, *kbptr_cuda, *vbptr_cuda;
    DTYPE  *apad_ptr=NULL;
    DTYPE *tmp_ptr=NULL;
    *info = 0;


    /* various argument checks 
    if (n < 0) {
        *info = -2;
    } 
    */
    if (*info != 0) {
        return *info;
    }

    //cudaDeviceSetLimit(cudaLimitStackSize, (MAXM1+MAXNM1)*(MAXM2+MAXNM2)*MAXNM1*MAXNM2)*sizeof(DTYPE);
    
    /* allocate GPU memory for inputs */
    cudaMallocManaged(&qptr_cuda, qsize); 
    cudaMallocManaged(&kptr_cuda, ksize); 
    cudaMallocManaged(&vptr_cuda, vsize); 
    cudaMallocManaged(&sptr_cuda, ssize); 
    cudaMallocManaged(&ybptr_cuda, vsize); 


    /* allocate GPU memory for outputs and temps */
    cudaMallocManaged(&apad_ptr, apadsize); 
    cudaMallocManaged(&tmp_ptr, tmpsize); 
    cudaMallocManaged(&qbptr_cuda, qsize); 
    cudaMallocManaged(&kbptr_cuda, ksize); 
    cudaMallocManaged(&vbptr_cuda, vsize); 

    /* clear temps*/
    //cudaMemset(apad_ptr, 0, apadsize);
    //cudaMemset(tmp_ptr, 0, tmpsize);



    /* copy inputs to GPU */
    cudaMemcpy(qptr_cuda , qptr, qsize, cudaMemcpyHostToDevice);
    cudaMemcpy(kptr_cuda , kptr, ksize, cudaMemcpyHostToDevice);
    cudaMemcpy(vptr_cuda , vptr, vsize, cudaMemcpyHostToDevice);
    cudaMemcpy(sptr_cuda , sptr, ssize, cudaMemcpyHostToDevice);
    cudaMemcpy(ybptr_cuda , ybptr, vsize, cudaMemcpyHostToDevice);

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

    drel_attn_lop_perform<<<numBlocks, threadsPerBlock>>>(nbatch, nbhd_type, m1, m2, nm1, nm2, 
                  dk, dv, qptr_cuda, kptr_cuda, vptr_cuda, sptr_cuda, ybptr_cuda, 
                  qbptr_cuda, kbptr_cuda, vbptr_cuda, apad_ptr, tmp_ptr, &fail);



    //           tmp_ptr, apad_ptr, &fail);
    cudaDeviceSynchronize();
    //printf("drel_attn_lop: done\n");
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("drel_attn_lop: CUDA error: %s\n", cudaGetErrorString(err));
    }

    /* copy outputs to CPU */
    cudaMemcpy(qbptr, qbptr_cuda , qsize, cudaMemcpyDeviceToHost);
    cudaMemcpy(kbptr, kbptr_cuda , ksize, cudaMemcpyDeviceToHost);
    cudaMemcpy(vbptr, vbptr_cuda , vsize, cudaMemcpyDeviceToHost);

    /* free cuda memory */
    cudaFree(tmp_ptr); 
    cudaFree(apad_ptr); 
    cudaFree(vbptr_cuda); 
    cudaFree(kbptr_cuda); 
    cudaFree(qbptr_cuda); 
    cudaFree(ybptr_cuda); 
    cudaFree(sptr_cuda); 
    cudaFree(vptr_cuda); 
    cudaFree(kptr_cuda); 
    cudaFree(qptr_cuda); 

    *info = fail;
    return *info;
} 

extern "C" magma_int_t
       smegma_drel_attn_lop( magma_int_t nbatch, magma_int_t nbhd_type, magma_int_t m1, magma_int_t m2, magma_int_t nm1, 
       magma_int_t nm2, magma_int_t dk, magma_int_t dv, DPTR qptr,  DPTR kptr,  DPTR vptr,  DPTR sptr,  DPTR ybptr,  
          DPTR qbptr,  DPTR kbptr,  DPTR vbptr,  magma_int_t *info)
{
    smegma_drel_attn_lop_gpu(nbatch, nbhd_type, m1, m2, nm1, nm2, dk, dv, qptr, kptr, vptr, sptr, ybptr, 
          qbptr, kbptr, vbptr, info );
    return *info;
}


//magma_int_t
//smegma_drel_attn_lop( magma_int_t nbatch, magma_int_t nbhd_type, magma_int_t m1,
//     magma_int_t m2, magma_int_t nm1, magma_int_t nm2, magma_int_t dk, magma_int_t dv, magmaDouble_ptr qptr,
//     magmaDouble_ptr kptr,  magmaDouble_ptr vptr,  magmaDouble_ptr sptr,  magmaDouble_ptr ybptr,
//        magmaDouble_ptr qbptr,  magmaDouble_ptr kbptr, magmaDouble_ptr vbptr, magma_int_t *info);

