#include <iostream>
#include <math.h>
#include "magma_internal.h"
#include <cuda.h>


#include "smegma_vars.h"

#define DATA_TYPE float
#define DTYPE float
#define DPTR magmaFloat_ptr 
#include <float.h>
#define MAXNUM FLT_MAX
#define PI    3.141592653589793
// sqrt(2pi) */
#define s2pi  2.50662827463100050242E0

#define RANDMAX 4294967295
__device__
uint32_t seed32 = 134775813U;

__device__
DATA_TYPE  srandom_u32() {
    seed32 = seed32*48271U;
    return((DATA_TYPE)seed32/RANDMAX);
}


__device__
void box_mueller(DATA_TYPE *out) {
  DATA_TYPE   u, r, theta;  
  u = srandom_u32();
  r = sqrt(-2.0 * log(u));
  theta = 2.0 * PI * srandom_u32();
  out[0] = r * cos(theta);
  out[1] = r * sin(theta);
}

#if 0 //erfcinv already defined
/*							polevl.c
 * Evaluates polynomial of degree N:
 *
 *                     2          N
 * y  =  C  + C x + C x  +...+ C x
 *        0    1     2          N
 *
 * Coefficients are stored in reverse order:
 *
 * coef[0] = C  , ..., coef[N] = C  .
 *            N                   0
 *
 *  The function p1evl() assumes that coef[N] = 1.0 and is
 * omitted from the array.  Its calling arguments are
 * otherwise the same as polevl().
 *
 *
 * SPEED:
 *
 * In the interest of speed, there are no checks for out
 * of bounds arithmetic.  This routine is used by most of
 * the functions in the library.  Depending on available
 * equipment features, the user may wish to rewrite the
 * program in microcode or assembly language.
 *
 */

/*
Cephes Math Library Release 2.1:  December, 1988
Copyright 1984, 1987, 1988 by Stephen L. Moshier
Direct inquiries to 30 Frost Street, Cambridge, MA 02140
*/


__device__
DATA_TYPE polevl( DATA_TYPE x, DATA_TYPE coef[], int N ) {
DATA_TYPE ans;
int i;
DATA_TYPE *p;

p = coef;
ans = *p++;
i = N;
do
	ans = ans * x  +  *p++;
while( --i );

return( ans );
}

/*							p1evl()	*/
/*                                          N
 * Evaluate polynomial when coefficient of x  is 1.0.
 * Otherwise same as polevl.
 */

__device__
DATA_TYPE p1evl( DATA_TYPE x, DATA_TYPE coef[], int N ) {
DATA_TYPE ans;
DATA_TYPE *p;
int i;

p = coef;
ans = x + *p++;
i = N-1;

do
	ans = ans * x  + *p++;
while( --i );

return( ans );
}

/*							ndtri.c
 *
 *	Inverse of Normal distribution function
 *
 *
 *
 * SYNOPSIS:
 *
 * double x, y, ndtri();
 *
 * x = ndtri( y );
 *
 *
 *
 * DESCRIPTION:
 *
 * Returns the argument, x, for which the area under the
 * Gaussian probability density function (integrated from
 * minus infinity to x) is equal to y.
 *
 *
 * For small arguments 0 < y < exp(-2), the program computes
 * z = sqrt( -2.0 * log(y) );  then the approximation is
 * x = z - log(z)/z  - (1/z) P(1/z) / Q(1/z).
 * There are two rational functions P/Q, one for 0 < y < exp(-32)
 * and the other for y up to exp(-2).  For larger arguments,
 * w = y - 0.5, and  x/sqrt(2pi) = w + w**3 R(w**2)/S(w**2)).
 *
 *
 * ACCURACY:
 *
 *                      Relative error:
 * arithmetic   domain        # trials      peak         rms
 *    DEC      0.125, 1         5500       9.5e-17     2.1e-17
 *    DEC      6e-39, 0.135     3500       5.7e-17     1.3e-17
 *    IEEE     0.125, 1        20000       7.2e-16     1.3e-16
 *    IEEE     3e-308, 0.135   50000       4.6e-16     9.8e-17
 *
 *
 * ERROR MESSAGES:
 *
 *   message         condition    value returned
 * ndtri domain       x <= 0        -MAXNUM
 * ndtri domain       x >= 1         MAXNUM
 *
 */

/*
Cephes Math Library Release 2.1:  January, 1989
Copyright 1984, 1987, 1989 by Stephen L. Moshier
Direct inquiries to 30 Frost Street, Cambridge, MA 02140
*/


/* approximation for 0 <= |y - 0.5| <= 3/8 */
__device__
static DATA_TYPE P0[5] = {
-5.99633501014107895267E1,
 9.80010754185999661536E1,
-5.66762857469070293439E1,
 1.39312609387279679503E1,
-1.23916583867381258016E0,
};
__device__
static DATA_TYPE Q0[8] = {
/* 1.00000000000000000000E0,*/
 1.95448858338141759834E0,
 4.67627912898881538453E0,
 8.63602421390890590575E1,
-2.25462687854119370527E2,
 2.00260212380060660359E2,
-8.20372256168333339912E1,
 1.59056225126211695515E1,
-1.18331621121330003142E0,
};

/* Approximation for interval z = sqrt(-2 log y ) between 2 and 8
 * i.e., y between exp(-2) = .135 and exp(-32) = 1.27e-14.
 */
__device__
static DATA_TYPE P1[9] = {
 4.05544892305962419923E0,
 3.15251094599893866154E1,
 5.71628192246421288162E1,
 4.40805073893200834700E1,
 1.46849561928858024014E1,
 2.18663306850790267539E0,
-1.40256079171354495875E-1,
-3.50424626827848203418E-2,
-8.57456785154685413611E-4,
};
__device__
static DATA_TYPE Q1[8] = {
/*  1.00000000000000000000E0,*/
 1.57799883256466749731E1,
 4.53907635128879210584E1,
 4.13172038254672030440E1,
 1.50425385692907503408E1,
 2.50464946208309415979E0,
-1.42182922854787788574E-1,
-3.80806407691578277194E-2,
-9.33259480895457427372E-4,
};

/* Approximation for interval z = sqrt(-2 log y ) between 8 and 64
 * i.e., y between exp(-32) = 1.27e-14 and exp(-2048) = 3.67e-890.
 */

__device__
static DATA_TYPE P2[9] = {
  3.23774891776946035970E0,
  6.91522889068984211695E0,
  3.93881025292474443415E0,
  1.33303460815807542389E0,
  2.01485389549179081538E-1,
  1.23716634817820021358E-2,
  3.01581553508235416007E-4,
  2.65806974686737550832E-6,
  6.23974539184983293730E-9,
};
__device__
static DATA_TYPE Q2[8] = {
/*  1.00000000000000000000E0,*/
  6.02427039364742014255E0,
  3.67983563856160859403E0,
  1.37702099489081330271E0,
  2.16236993594496635890E-1,
  1.34204006088543189037E-2,
  3.28014464682127739104E-4,
  2.89247864745380683936E-6,
  6.79019408009981274425E-9,
};


__device__
DATA_TYPE ndtri( DATA_TYPE y0) {
   DATA_TYPE x, y, z, y2, x0, x1;
   int code;

   if( y0 <= 0.0 ) {
	//mtherr( "ndtri", DOMAIN );
	return( -MAXNUM );
   }
   if( y0 >= 1.0 ) {
	//mtherr( "ndtri", DOMAIN );
	return( MAXNUM );
   }
   code = 1;
   y = y0;
   if( y > (1.0 - 0.13533528323661269189) ) /* 0.135... = exp(-2) */
	{
	y = 1.0 - y;
	code = 0;
   }

   if( y > 0.13533528323661269189 ) {
	y = y - 0.5;
	y2 = y * y;
	x = y + y * (y2 * polevl( y2, P0, 4)/p1evl( y2, Q0, 8 ));
	x = x * s2pi;
	return(x);
   }

   x = sqrt( -2.0 * log(y) );
   x0 = x - log(x)/x;
   z = 1.0/x;
   if( x < 8.0 ) /* y > exp(-32) = 1.2664165549e-14 */
	x1 = z * polevl( z, P1, 8 )/p1evl( z, Q1, 8 );
   else
	x1 = z * polevl( z, P2, 8 )/p1evl( z, Q2, 8 );
   x = x0 - x1;
   if( code != 0 )
	x = -x;
   return( x );
}

__device__
DATA_TYPE erfcinv(DATA_TYPE y) {
    DATA_TYPE x;
    x=ndtri((2.0-y)/2.0)/sqrt(2.0);
    return(x);
}
#endif

__device__
DATA_TYPE trnd(DATA_TYPE l,DATA_TYPE u) {
   DATA_TYPE x[2];
   while (1) {
      box_mueller(x);
      if (x[0]>l && x[0]<u) return(x[0]);
      if (x[1]>l && x[1]<u) return(x[1]);
   }
}

__device__
DATA_TYPE  tn(DATA_TYPE l, DATA_TYPE u) {
    DATA_TYPE tol=2;  // controls switch between methods
    if (fabs(u-l)>tol) {
        return(trnd(l,u));
    } else {
        DATA_TYPE pl,pu,x;
        DATA_TYPE usmp = srandom_u32();
        pl=erfc(l/sqrt(2.0))/2;
        pu=erfc(u/sqrt(2.0))/2;
        x=sqrt(2.0)*erfcinv(2*(pl-(pl-pu)*usmp));
        return(x);
    }
}

__device__
DATA_TYPE  ntail(DATA_TYPE l, DATA_TYPE u) {
    /*# samples from the standard multivariate normal distribution,
    # truncated over the region [l,u]
    # uses acceptance-rejection from Rayleigh distr. 
    # similar to Marsaglia (1964);
    */
    DATA_TYPE x,c,f,ur,r;
    c=l*l/2;
    f=expm1(c-u*u/2);
    while (1) {
      ur = srandom_u32();

      x=c-log(1+ur*f);  // sample using Rayleigh
      r = srandom_u32();
      if (r*r*x < c) break;
    }
    x=sqrt(2*x); //# this Rayleigh transform can be delayed till the end
    return(x);
}

__device__
DATA_TYPE  trandnc(DATA_TYPE l, DATA_TYPE u) {
     DATA_TYPE  a=.66; /*  treshold for switching between methods */
     if (l>a) {
         return(ntail(l,u));
     } else if  (u< -a ) {
         return(-ntail(-u,-l));
     } else {
         return(tn(l,u));
     }
}


__global__
void stggen(DTYPE *mu, DTYPE *x, int dim) {

    DTYPE *mp, *xp, m;
    int i, ibatch;
    ibatch = threadIdx.x;
    seed32 += (uint32_t) (2*threadIdx.x);
    xp = &x[ibatch*dim];
    mp = &mu[ibatch*dim];
    for(i=0; i<dim; ++i) {
         m = mp[i];
         xp[i] = m + trandnc(-m,MAXNUM);
    }
}


extern "C" magma_int_t
magma_stggen_gpu_shared( magma_int_t dim, DPTR dm, DPTR dx,  magma_int_t nbatch,  magma_int_t *seed, magma_int_t *info)
{

    /* Local variables */
    DTYPE *dx_cuda, *dm_cuda;
    int array_size= nbatch*dim*sizeof(DTYPE);
    uint32_t useed;
    *info = 0;
    if (*info != 0) {
        return *info;
    }

    /* set random seed  */
    useed = (uint32_t) *seed;
    cudaMemcpy(&seed32 , &useed, sizeof(uint32_t), cudaMemcpyHostToDevice);

    cudaMallocManaged(&dm_cuda, array_size);
    cudaMallocManaged(&dx_cuda, array_size);
    cudaMemcpy(dm_cuda , dm, array_size, cudaMemcpyHostToDevice);
    
    stggen <<<1, (nbatch)>>>(dm_cuda, dx_cuda, dim);

    cudaDeviceSynchronize();
    cudaMemcpy(dx, dx_cuda , array_size, cudaMemcpyDeviceToHost);

    cudaFree(dm_cuda);
    cudaFree(dx_cuda);

    /* return seed */
    cudaMemcpy(&useed, &seed32 , sizeof(uint32_t), cudaMemcpyDeviceToHost);
    *seed = (magma_int_t) useed; 
    
    *info = 0;
    return *info;
} 

extern "C" magma_int_t
smegma_stggen( magma_int_t dim, DPTR dm,  DPTR dx,   magma_int_t nbatch,  magma_int_t *seed, magma_int_t *info)
{
    magma_stggen_gpu_shared( dim,  dm, dx,  nbatch,  seed, info);
    return *info;
}


