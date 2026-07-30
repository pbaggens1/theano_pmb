#!/usr/bin/env python

"""
Python interface to SMEGMA toolkit.
"""

from __future__ import absolute_import, division, print_function

import sys
import ctypes
import atexit
import numpy as np

from . import cuda
from . import misc

# Load SMEGMA library:
if 'linux' in sys.platform:
    #_libpbgpu_libname_list = ['/home/paul.baggenstoss/software/pbgpu/lib/libpbgpu.so']
    _libpbgpu_libname_list = ['libpbgpu.so']
elif sys.platform == 'darwin':
    _libpbgpu_libname_list = ['pbgpu.so', 'libpbgpu.dylib']
elif sys.platform == 'win32':
    _libpbgpu_libname_list = ['pbgpu.dll']
else:
    raise RuntimeError('unsupported platform')

_load_err = ''
for _lib in _libpbgpu_libname_list:
    try:
        _libpbgpu = ctypes.cdll.LoadLibrary(_lib)
    except OSError:
        _load_err += ('' if _load_err == '' else ', ') + _lib
    else:
        _load_err = ''
        break
if _load_err:
    raise OSError('%s not found' % _load_err)

c_int_type = ctypes.c_longlong

# Exceptions corresponding to various SMEGMA errors:
# _libpbgpu.pbgpu_strerror.restype = ctypes.c_char_p
#_libpbgpu.pbgpu_strerror.argtypes = [c_int_type]
def pbgpu_strerror(error):
    """
    Return string corresponding to specified SMEGMA error code.
    """
    if error != 0:
         rval = 'pbgpu error ' + str(error)
    else:
         rval = 'zero error'
    return rval

class SmegmaError(Exception):
    def __init__(self, status, info=None):
        self._status = status
        self._info = info
        errstr = "%s (Code: %d)" % (pbgpu_strerror(status), status)
        super(SmegmaError,self).__init__(errstr)


def pbgpuCheckStatus(status):
    """
    Raise an exception corresponding to the specified SMEGMA status code.
    """

    if status != 0:
        raise SmegmaError(status)

# Utility functions:
#_libpbgpu.pbgpu_version.argtypes = [ctypes.c_void_p,
#    ctypes.c_void_p, ctypes.c_void_p]

def pbgpu_version():
    """
    Get SMEGMA version.
    """
    majv = c_int_type()
    minv = c_int_type()
    micv = c_int_type()
    #_libpbgpu.pbgpu_version(ctypes.byref(majv),
    #    ctypes.byref(minv), ctypes.byref(micv))
    majv.value=1
    minv.value=0
    micv.value=0
    return (majv.value, minv.value, micv.value)
def pbgpu_init():
    """
    Initialize SMEGMA.
    """

def pbgpu_finalize():
    """
    Finalize SMEGMA.
    """

    ret_val = 0

def pbgpu_getdevice_arch():
    """
    Get device architecture.
    """
    arch = 'gpu'
    return arch

def pbgpu_getdevice():
    """
    Get current device used by SMEGMA.
    """
    return 'gpu'

def pbgpu_setdevice(dev):
    """
    Get current device used by SMEGMA.
    """
    do_nothing = 0

def pbgpu_device_sync():
    """
    Synchronize device used by SMEGMA.
    """
    do_nothing = 0


#---- PMB ----
_libpbgpu.pbgpu_dinv_nl.restype = int
_libpbgpu.pbgpu_dinv_nl.argtypes = [c_int_type, c_int_type,
                                  c_int_type, c_int_type,
                                  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_void_p]

def pbgpu_dinv_nl(n, m, nl, nbatch, a, b, x, y):
    info = c_int_type()
    status = _libpbgpu.pbgpu_dinv_nl(n, m, nl, nbatch, int(a), int(b), int(x), int(y), ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_sinv_nl.restype = int
_libpbgpu.pbgpu_sinv_nl.argtypes = [c_int_type, c_int_type,
                                  c_int_type, c_int_type,
                                  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_void_p]

def pbgpu_sinv_nl(n, m, nl, nbatch, a, b, x, y):
    info = c_int_type()
    status = _libpbgpu.pbgpu_sinv_nl(n, m, nl, nbatch, int(a), int(b), int(x), int(y), ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_slu_det.restype = int
_libpbgpu.pbgpu_slu_det.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, 
                                  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  c_int_type, c_int_type, c_int_type, c_int_type, ctypes.c_void_p]
def pbgpu_slu_det(A, x, y, ld, B, piv, N, nbatch, ifwd, itrans):
    info = c_int_type()
    status = _libpbgpu.pbgpu_slu_det(int(A), int(x), int(y),  int(ld), int(B), int(piv), \
            N, nbatch, ifwd, itrans, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_slu_solv.restype = int
_libpbgpu.pbgpu_slu_solv.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  c_int_type, c_int_type, c_int_type, ctypes.c_void_p]

def pbgpu_slu_solv(y, B, piv, x, N, nbatch, dummy):
    info = c_int_type()
    status = _libpbgpu.pbgpu_slu_solv(int(y),  int(B), int(piv), int(x), N, nbatch, dummy, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_dlu_det.restype = int
_libpbgpu.pbgpu_dlu_det.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, 
                                  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  c_int_type, c_int_type, c_int_type, c_int_type, ctypes.c_void_p]
def pbgpu_dlu_det(A, x, y, ld, B, piv, N, nbatch, ifwd, itrans):
    info = c_int_type()
    status = _libpbgpu.pbgpu_dlu_det(int(A), int(x), int(y),  int(ld), int(B), int(piv), \
            N, nbatch, ifwd, itrans, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_dlu_solv.restype = int
_libpbgpu.pbgpu_dlu_solv.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  c_int_type, c_int_type, c_int_type, ctypes.c_void_p]

def pbgpu_dlu_solv(y, B, piv, x, N, nbatch, dummy):
    info = c_int_type()
    status = _libpbgpu.pbgpu_dlu_solv(int(y),  int(B), int(piv), int(x), N, nbatch, dummy, ctypes.byref(info))
    magmaCheckStatus(status)


_libpbgpu.pbgpu_spotrf_gpu_batch.restype = int
_libpbgpu.pbgpu_spotrf_gpu_batch.argtypes = [c_int_type,
                                  c_int_type,
                                  ctypes.c_void_p,
                                  c_int_type,
                                  c_int_type,
                                  ctypes.c_void_p]
def pbgpu_spotrf_gpu_batch(uplo, n, A, lda, nbatch):
    """
    Cholesky factorization of positive symmetric matrix.
    """

    uplo = _uplo_conversion[uplo]
    info = c_int_type()
    status = _libpbgpu.pbgpu_spotrf_gpu_batch(uplo, n, int(A), lda, nbatch, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_dpotrf_gpu_batch.restype = int
_libpbgpu.pbgpu_dpotrf_gpu_batch.argtypes = [c_int_type,
                                  c_int_type,
                                  ctypes.c_void_p,
                                  c_int_type,
                                  c_int_type,
                                  ctypes.c_void_p]
def pbgpu_dpotrf_gpu_batch(uplo, n, A, lda, nbatch):
    """
    Cholesky factorization of positive symmetric matrix.
    """

    uplo = _uplo_conversion[uplo]
    info = c_int_type()
    status = _libpbgpu.pbgpu_dpotrf_gpu_batch(uplo, n, int(A), lda, nbatch, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_schol_solv.restype = int
_libpbgpu.pbgpu_schol_solv.argtypes = [c_int_type,
                                  c_int_type,
                                  c_int_type,
                                  ctypes.c_void_p,
                                  ctypes.c_void_p,
                                  ctypes.c_void_p,
                                  c_int_type,
                                  ctypes.c_void_p]

def pbgpu_schol_solv(uplo, n, m, A, b, c, nbatch):
    """
    Cholesky factorization of positive symmetric matrix.
    """

    uplo = _uplo_conversion[uplo]
    info = c_int_type()
    status = _libpbgpu.pbgpu_schol_solv(uplo, n, m, int(A), int(b),  int(c), nbatch, ctypes.byref(info))
    magmaCheckStatus(status)


_libpbgpu.pbgpu_dchol_solv.restype = int
_libpbgpu.pbgpu_dchol_solv.argtypes = [c_int_type,
                                  c_int_type,
                                  c_int_type,
                                  ctypes.c_void_p,
                                  ctypes.c_void_p,
                                  ctypes.c_void_p,
                                  c_int_type,
                                  ctypes.c_void_p]

def pbgpu_dchol_solv(uplo, n, m, A, b, c, nbatch):
    """
    Cholesky factorization of positive symmetric matrix.
    """

    uplo = _uplo_conversion[uplo]
    info = c_int_type()
    status = _libpbgpu.pbgpu_dchol_solv(uplo, n, m, int(A), int(b),  int(c), nbatch, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_sbatched_dot.restype = int
_libpbgpu.pbgpu_sbatched_dot.argtypes = [ c_int_type, c_int_type, c_int_type,
                              c_int_type, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  c_int_type, ctypes.c_void_p]

def pbgpu_sbatched_dot(nA, mA, nB, mB, A, B, C, nbatch):
    info = c_int_type()
    status = _libpbgpu.pbgpu_sbatched_dot(nA, mA, nB, mB, int(A), int(B), int(C), nbatch, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_dbatched_dot.restype = int
_libpbgpu.pbgpu_dbatched_dot.argtypes = [ c_int_type, c_int_type, c_int_type,
                              c_int_type, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  c_int_type, ctypes.c_void_p]

def pbgpu_dbatched_dot(nA, mA, nB, mB, A, B, C, nbatch):
    info = c_int_type()
    status = _libpbgpu.pbgpu_dbatched_dot(nA, mA, nB, mB, int(A), int(B), int(C), nbatch, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_dtri_solv.restype = int
_libpbgpu.pbgpu_dtri_solv.argtypes = [c_int_type, c_int_type, c_int_type, c_int_type,
                                  ctypes.c_void_p,
                                  ctypes.c_void_p,
                                  c_int_type,
                                  ctypes.c_void_p]

def pbgpu_dtri_solv(uplo, trans, n, m, A, b, nbatch):
    """
    Cholesky factorization of positive symmetric matrix.
    """

    uplo = _uplo_conversion[uplo]
    info = c_int_type()
    status = _libpbgpu.pbgpu_dtri_solv(uplo, trans, n, m, int(A), int(b),  nbatch, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_stri_solv.restype = int
_libpbgpu.pbgpu_stri_solv.argtypes = [c_int_type, c_int_type, c_int_type, c_int_type,
                                  ctypes.c_void_p,
                                  ctypes.c_void_p,
                                  c_int_type,
                                  ctypes.c_void_p]

def pbgpu_stri_solv(uplo, trans, n, m, A, b, nbatch):
    """
    Cholesky factorization of positive symmetric matrix.
    """

    uplo = _uplo_conversion[uplo]
    info = c_int_type()
    status = _libpbgpu.pbgpu_stri_solv(uplo, trans, n, m, int(A), int(b),  nbatch, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_dlevinson.restype = int
_libpbgpu.pbgpu_dlevinson.argtypes = [c_int_type, ctypes.c_void_p, ctypes.c_void_p,
                                       c_int_type, c_int_type, ctypes.c_void_p]

def pbgpu_dlevinson(p, A, j, direc, nbatch):
    info = c_int_type()
    status = _libpbgpu.pbgpu_dlevinson(p, int(A), int(j), direc, nbatch, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_slevinson.restype = int
_libpbgpu.pbgpu_slevinson.argtypes = [c_int_type, ctypes.c_void_p, ctypes.c_void_p,
                                       c_int_type, c_int_type, ctypes.c_void_p]

def pbgpu_slevinson(p, A, j, direc, nbatch):
    info = c_int_type()
    status = _libpbgpu.pbgpu_slevinson(p, int(A), int(j), direc, nbatch, ctypes.byref(info))
    magmaCheckStatus(status)


_libpbgpu.pbgpu_sar2rc.restype = int
_libpbgpu.pbgpu_sar2rc.argtypes = [c_int_type, ctypes.c_void_p, ctypes.c_void_p, c_int_type, c_int_type, ctypes.c_void_p]

def pbgpu_sar2rc(p, a, j, direc, nbatch):
    info = c_int_type()
    status = _libpbgpu.pbgpu_sar2rc(p, int(a), int(j), direc, nbatch, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_dar2rc.restype = int
_libpbgpu.pbgpu_dar2rc.argtypes = [c_int_type, ctypes.c_void_p, ctypes.c_void_p, c_int_type, c_int_type, ctypes.c_void_p]

def pbgpu_dar2rc(p, a, j, direc, nbatch):
    info = c_int_type()
    status = _libpbgpu.pbgpu_dar2rc(p, int(a), int(j), direc, nbatch, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_stoep_solv.restype = int
_libpbgpu.pbgpu_stoep_solv.argtypes = [c_int_type, c_int_type, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, c_int_type, ctypes.c_void_p]

def pbgpu_stoep_solv(n, M, r, q, h, ldet, nbatch):
    info = c_int_type()
    status = _libpbgpu.pbgpu_stoep_solv(n, M, int(r), int(q), int(h),  int(ldet), \
              nbatch, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_dtoep_solv.restype = int
_libpbgpu.pbgpu_dtoep_solv.argtypes = [c_int_type, c_int_type, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, c_int_type, ctypes.c_void_p]

def pbgpu_dtoep_solv(n, M, r, q, h, ldet, nbatch):
    info = c_int_type()
    status = _libpbgpu.pbgpu_dtoep_solv(n, M, int(r), int(q), int(h),  int(ldet), \
              nbatch, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_diir.restype = int
_libpbgpu.pbgpu_diir.argtypes = [c_int_type, c_int_type, ctypes.c_void_p, ctypes.c_void_p, c_int_type, ctypes.c_void_p]

def pbgpu_diir(p, N, a, x, nbatch):
    info = c_int_type()
    status = _libpbgpu.pbgpu_diir(p, N, int(a), int(x), nbatch, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_siir.restype = int
_libpbgpu.pbgpu_siir.argtypes = [c_int_type, c_int_type, ctypes.c_void_p, ctypes.c_void_p, c_int_type, ctypes.c_void_p]

def pbgpu_siir(p, N, a, x, nbatch):
    info = c_int_type()
    status = _libpbgpu.pbgpu_siir(p, N, int(a), int(x), nbatch, ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_dtggen.restype = int
_libpbgpu.pbgpu_dtggen.argtypes = [c_int_type, ctypes.c_void_p, ctypes.c_void_p, c_int_type, ctypes.c_void_p, ctypes.c_void_p]

def pbgpu_dtggen(dim, mu, x, nbatch, seed):
    info = c_int_type()
    status = _libpbgpu.pbgpu_dtggen(dim, int(mu), int(x), nbatch, int(seed), ctypes.byref(info))
    magmaCheckStatus(status)

_libpbgpu.pbgpu_stggen.restype = int
_libpbgpu.pbgpu_stggen.argtypes = [c_int_type, ctypes.c_void_p, ctypes.c_void_p, c_int_type, ctypes.c_void_p, ctypes.c_void_p]

def pbgpu_stggen(dim, mu, x, nbatch, seed):
    info = c_int_type()
    status = _libpbgpu.pbgpu_stggen(dim, int(mu), int(x), nbatch, int(seed), ctypes.byref(info))
    magmaCheckStatus(status)


_libpbgpu.pbgpu_ssp_exp.restype = int
_libpbgpu.pbgpu_ssp_exp.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, c_int_type, c_int_type, c_int_type, ctypes.c_void_p]

def pbgpu_ssp_exp(dW, dz, dlam, dldetr, dk, N, M, nbatch):
    info = c_int_type()
    status = _libpbgpu.pbgpu_ssp_exp(int(dW), int(dz), int(dlam), int(dldetr), int(dk), N,M,nbatch, ctypes.byref(info))
    magmaCheckStatus(status)

