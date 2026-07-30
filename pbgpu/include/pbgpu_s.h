/*
    -- MAGMA (version 2.5.2) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date November 2019

       @generated from include/magma_z.h, normal z -> d, Sun Nov 24 14:37:49 2019
*/

#ifndef MAGMA_S_H
#define MAGMA_S_H

#include "magma_types.h"
#include "magma_dgehrd_m.h"

#define MAGMA_REAL

#ifdef __cplusplus
extern "C" {
#endif

magma_int_t
pbgpu_slu_solv( magmaFloat_ptr yptr,  magmaFloat_ptr Bptr,  magmaFloat_ptr pivptr,  magmaFloat_ptr xptr, 
   magma_int_t N, magma_int_t nbatch, magma_int_t dummy, magma_int_t *info);

magma_int_t
pbgpu_dlu_solv( magmaDouble_ptr yptr,  magmaDouble_ptr Bptr,  magmaDouble_ptr pivptr,  magmaDouble_ptr xptr, 
   magma_int_t N, magma_int_t nbatch, magma_int_t dummy, magma_int_t *info);

magma_int_t
pbgpu_slu_det( magmaFloat_ptr Aptr,  magmaFloat_ptr xptr, magmaFloat_ptr yptr,
       magmaFloat_ptr ldptr,  magmaFloat_ptr Bptr,  magmaFloat_ptr pivptr, 
   magma_int_t N, magma_int_t nbatch, magma_int_t complx, magma_int_t itrans, magma_int_t *info);

magma_int_t
pbgpu_dlu_det( magmaDouble_ptr Aptr,  magmaDouble_ptr xptr,  magmaDouble_ptr yptr, 
   magmaDouble_ptr ldptr, magmaDouble_ptr Bptr,  magmaDouble_ptr pivptr, 
   magma_int_t N, magma_int_t nbatch, magma_int_t complx,  magma_int_t itrans, magma_int_t *info);

magma_int_t
pbgpu_srel_attn_lop( magma_int_t nbatch, magma_int_t nbhd_type, magma_int_t m1,
     magma_int_t m2, magma_int_t nm1, magma_int_t nm2, magma_int_t dk, magma_int_t dv, magmaFloat_ptr qptr,
     magmaFloat_ptr kptr,  magmaFloat_ptr vptr,  magmaFloat_ptr sptr,  magmaFloat_ptr ybptr,  
        magmaFloat_ptr qbptr,  magmaFloat_ptr kbptr, magmaFloat_ptr vbptr, magma_int_t *info);

magma_int_t
pbgpu_srel_attn( magma_int_t nbatch, magma_int_t nbhd_type, magma_int_t m1,
     magma_int_t m2, magma_int_t nm1, magma_int_t nm2, magma_int_t dk, magma_int_t dv, magmaFloat_ptr qptr,
     magmaFloat_ptr kptr,  magmaFloat_ptr vptr,  magmaFloat_ptr yptr,  magmaFloat_ptr aptr,  magma_int_t *info);

magma_int_t
pbgpu_ssp_exp( magmaFloat_ptr dW, magmaFloat_ptr dz, magmaFloat_ptr dlam, magmaFloat_ptr dCll, magmaFloat_ptr dldetr, magmaFloat_ptr dk, magma_int_t N, magma_int_t M, magma_int_t nbatch,  magma_int_t *info);

magma_int_t
pbgpu_sinv_nl(  magma_int_t n,  magma_int_t m,  magma_int_t nl, magma_int_t nbatch,
    magmaFloat_ptr da,  magmaFloat_ptr db,   magmaFloat_ptr dw, magmaFloat_ptr dx, magmaFloat_ptr dy,  magma_int_t *info);

magma_int_t
pbgpu_spotrf_gpu_batch(
    magma_uplo_t uplo, magma_int_t n,
    magmaFloat_ptr dA, magma_int_t ldda,
    int nbatch, magma_int_t *info );

magma_int_t
pbgpu_schol_solv(
    magma_uplo_t uplo, magma_int_t n, magma_int_t m,
    magmaFloat_ptr dA,  magmaFloat_ptr db, magmaFloat_ptr dc, int nbatch,  magma_int_t *info);

magma_int_t
pbgpu_sbatched_dot(
     magma_int_t nA, magma_int_t mA, magma_int_t nB, magma_int_t mB,
    magmaFloat_ptr dA,  magmaFloat_ptr dB, magmaFloat_ptr dC, int nbatch,  magma_int_t *info);

magma_int_t
pbgpu_stri_solv(
    magma_uplo_t uplo, magma_int_t trans, magma_int_t n, magma_int_t m,
    magmaFloat_ptr dA,  magmaFloat_ptr db, magma_int_t nbatch,  magma_int_t *info);

magma_int_t 
pbgpu_slevinson( 
    magma_int_t p, float * dr,     float * dj, magma_int_t dir,
    magma_int_t nbatch,  magma_int_t *info);

magma_int_t 
pbgpu_siir( 
    magma_int_t p, magma_int_t N, float * da, float * dx,
    magma_int_t nbatch,  magma_int_t *info);

magma_int_t
pbgpu_stoep_solv(
    magma_int_t n, magma_int_t M, float * dr, float * dq, float * dh, float *dl,
    magma_int_t nbatch,  magma_int_t *info);

magma_int_t
pbgpu_sar2rc(
    magma_int_t p, float * da, float * dj, magma_int_t dir, magma_int_t nbatch,  magma_int_t *info);

magma_int_t
pbgpu_stggen( magma_int_t dim, float * dm,  float * dx,   magma_int_t nbatch,  magma_int_t *seed, magma_int_t *info);


#ifdef __cplusplus
}
#endif

#undef MAGMA_REAL

#endif /* MAGMA_S_H */
