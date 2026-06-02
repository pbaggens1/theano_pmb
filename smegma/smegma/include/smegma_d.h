/*
    -- MAGMA (version 2.5.2) --
       Univ. of Tennessee, Knoxville
       Univ. of California, Berkeley
       Univ. of Colorado, Denver
       @date November 2019

       @generated from include/magma_z.h, normal z -> d, Sun Nov 24 14:37:49 2019
*/

#ifndef MAGMA_D_H
#define MAGMA_D_H

#include "magma_types.h"
#include "magma_dgehrd_m.h"

#define MAGMA_REAL

#ifdef __cplusplus
extern "C" {
#endif

magma_int_t
smegma_drel_attn_lop( magma_int_t nbatch, magma_int_t nbhd_type, magma_int_t m1,
     magma_int_t m2, magma_int_t nm1, magma_int_t nm2, magma_int_t dk, magma_int_t dv, magmaDouble_ptr qptr,
     magmaDouble_ptr kptr,  magmaDouble_ptr vptr,  magmaDouble_ptr sptr,  magmaDouble_ptr ybptr,  
        magmaDouble_ptr qbptr,  magmaDouble_ptr kbptr, magmaDouble_ptr vbptr, magma_int_t *info);


magma_int_t
smegma_drel_attn( magma_int_t nbatch, magma_int_t nbhd_type, magma_int_t m1, 
     magma_int_t m2, magma_int_t nm1, magma_int_t nm2, magma_int_t dk, magma_int_t dv, magmaDouble_ptr qptr,  
     magmaDouble_ptr kptr,  magmaDouble_ptr vptr,  magmaDouble_ptr yptr,  magmaDouble_ptr aptr,  magma_int_t *info);

magma_int_t
smegma_dinv_nl(  magma_int_t n,  magma_int_t m,  magma_int_t nl, magma_int_t nbatch,
    magmaDouble_ptr da,  magmaDouble_ptr db,   magmaDouble_ptr dw, magmaDouble_ptr dx, magmaDouble_ptr dy,  magma_int_t *info);

magma_int_t
smegma_dpotrf_gpu_batch(
    magma_uplo_t uplo, magma_int_t n,
    magmaDouble_ptr dA, magma_int_t ldda,
    int nbatch, magma_int_t *info );

magma_int_t
smegma_dchol_solv(
    magma_uplo_t uplo, magma_int_t n, magma_int_t m,
    magmaDouble_ptr dA,  magmaDouble_ptr db, magmaDouble_ptr dc, int nbatch,  magma_int_t *info);

magma_int_t
smegma_dbatched_dot( magma_int_t nA, magma_int_t mA, magma_int_t nB, magma_int_t mB,
    magmaDouble_ptr dA,  magmaDouble_ptr dB, magmaDouble_ptr dC, int nbatch,  magma_int_t *info);

magma_int_t
smegma_dtri_solv(
    magma_uplo_t uplo, magma_int_t trans, magma_int_t n, magma_int_t m,
    magmaDouble_ptr dA,  magmaDouble_ptr db, magma_int_t nbatch,  magma_int_t *info);


magma_int_t 
smegma_diir( 
    magma_int_t p, magma_int_t N, double * da, double * dx,
    magma_int_t nbatch,  magma_int_t *info);

magma_int_t
smegma_dtoep_solv(
    magma_int_t n, magma_int_t M, double * dr, double * dq, double * dh, double *dl,
    magma_int_t nbatch,  magma_int_t *info);

magma_int_t 
smegma_dlevinson( 
    magma_int_t p, double * dr,     double * dj, magma_int_t dir,
    magma_int_t nbatch,  magma_int_t *info);

magma_int_t
smegma_dar2rc(
    magma_int_t p, double * da, double * dj, magma_int_t dir, magma_int_t nbatch,  magma_int_t *info);

magma_int_t
smegma_dtggen( magma_int_t dim, double * dm,  double * dx,   magma_int_t nbatch,  magma_int_t *seed, magma_int_t *info);

magma_int_t
smegma_dsp_exp( magmaDouble_ptr dW, magmaDouble_ptr dz, magmaDouble_ptr dlam, magmaDouble_ptr dCll, magmaDouble_ptr dldetr, magmaDouble_ptr dk, magma_int_t N, magma_int_t M, magma_int_t nbatch,  magma_int_t *info);


#ifdef __cplusplus
}
#endif

#undef MAGMA_REAL

#endif /* MAGMA_D_H */
