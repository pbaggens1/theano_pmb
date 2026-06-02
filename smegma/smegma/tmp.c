/*********************************************************************
 *
 * File: h0util.c
 * Description:
 * Author: Paul Baggenstoss
 *
 * $Date: 2015/02/17 19:43:07 $
 * $Revision: 1.2 $
 * $Id: h0util.c,v 1.2 2015/02/17 19:43:07 pmb Exp $
 *
 * Revision History:
 *
 ********************************************************************/

/***** Include Statements *******************************************/

#include "h0.h"

#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>

#include "libutil.h"
#include "util_math.h"
#include "util_matrix.h"

/***** Defines ******************************************************/

#define DEBUG 0

#define MAX_DIM 30

#define BAD (-DBL_MAX)

/***** Type Definitions *********************************************/

/***** Global Variable Definitions **********************************/

/***** Local Variable Definitions ***********************************/

/***** Local Function Prototypes ************************************/

void make_a(double * indexes, int M, int N, double *A);

double testd(double *d, int n);

void bksb1(double a[], int n, double b[]);

void bksb2(double a[], int n, double b[]);

double testlam(double *lam, double *A, int n, int m, double *d);

void hessn_solv(double *d, double *A, int n, int m,
  double *dt, double *ldeth, double *work, DATA_TYPE * Awork);

/***** Macro Definitions ********************************************/

/***** Function Definitions *****************************************/

void h0( double t[], int n, int m, int type, double parms[],
                int parmsize, double lp[], double **ic, int *n_ic) {

    int debug=0,i;
    if(debug) {
        printf("H0 type %d , %d by %d\n",type,n,m);
        for(i=0; i<m; ++i) printf("%19.14e\n",t[i]);
    if(type==35) for(i=0; i<6; ++i) printf("parm(%d)= %19.14e\n",i,parms[i]);
    }

    switch(type) {
       case 2:
       {
           int i,k1,k2,N;
           double s2 = sqrt(2.0),noij;
           double ls = log(sqrt(2/M_PI));
           k1 = (int) parms[0];
           k2 = (int) parms[1];
           if(k1 >= k2) oops("H0(2): Bad order.");
           N = (int) parms[2];
           if(m != 2) oops("m ~= 2");

           noij = 0;
           for(i=1; i<=N; ++i) noij += log((double)i);
           for(i=1; i<=(k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k2-k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(N-k2); ++i) noij -= log((double)i);

           for(i=0; i<n; ++i)  {
             lp[i] = noij
                  + (k1-1) * lerf(t[i]/s2)
                  + ls -t[i]*t[i]/2
                  + (k2-k1-1) * dlerf(t[i+n]/s2,t[i]/s2)
                  + (N-k2) * lerfc(t[i+n]/s2)
                  + ls - t[i+n]*t[i+n]/2;
           }
       }
       break;

       case 3:
       {
           int i,k1,k2,N;
           double noij;
           double ls = log(0.5);
           k1 = (int) parms[0];
           k2 = (int) parms[1];
           if(k1 >= k2) oops("H0(3): Bad order.");
           N = (int) parms[2];
           if(m != 2) oops("m ~= 2");

           noij = 0;
           for(i=1; i<=N; ++i) noij += log((double)i);
           for(i=1; i<=(k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k2-k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(N-k2); ++i) noij -= log((double)i);

           for(i=0; i<n; ++i)  {
             lp[i] = noij
                  + (k1-1) * ldiff(0.0,-t[i]/2)
                  + (k2-k1-1) * ldiff(-t[i]/2,-t[i+n]/2)
                  + (N-k2) * (-t[i+n]/2)
                  + ls -t[i]/2
                  + ls - t[i+n]/2;
           }
       }
       break;

      case 37:
       {
           int i,k1,N;
           double noij;
           double ls = log(0.5);
           k1 = (int) parms[0];
           N = (int) parms[1];
           if(k1 > N) oops("H0(3): Bad order.");
           if(m != 1) oops("m ~= 1");

           noij = 0;
           for(i=1; i<=N; ++i) noij += log((double)i);
           for(i=1; i<=(k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(N-k1); ++i) noij -= log((double)i);

           for(i=0; i<n; ++i)  {
             lp[i] = noij
                  + (k1-1) * ldiff(0.0,-t[i]/2)
                  + (N-k1) * (-t[i]/2)
                  + ls -t[i]/2;
            }
       }
       break;

       case 4:
       {
           int i,k1,k2,k3,N;
           double noij;
           double ls = log(0.5);
           k1 = (int) parms[0];
           k2 = (int) parms[1];
           k3 = (int) parms[2];
           if(k1 >= k2 || k2 >= k3) oops("H0(4): Bad order.");
           N = (int) parms[3];
           if(m != 3) oops("H0: m ~= 3");

           noij = 0;
           for(i=1; i<=N; ++i) noij += log((double)i);
           for(i=1; i<=(k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k2-k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k3-k2-1); ++i) noij -= log((double)i);
           for(i=1; i<=(N-k3); ++i) noij -= log((double)i);

           for(i=0; i<n; ++i)  {
             lp[i] = noij
                  + (k1-1) * ldiff(0,-t[i]/2)
                  + (k2-k1-1) * ldiff(-t[i]/2,-t[i+n]/2)
                  + (k3-k2-1) * ldiff(-t[i+n]/2,-t[i+2*n]/2)
                  + (N-k3) * (-t[i+2*n]/2)
                  + ls - t[i+2*n]/2
                  + ls - t[i+n]/2
                  + ls - t[i]/2;
           }
       }
       break;


       case 25:
       {
           int i,k1,k2,k3,k4,N;
           double noij;
           double ls = log(0.5);
           k1 = (int) parms[0];
           k2 = (int) parms[1];
           k3 = (int) parms[2];
           k4 = (int) parms[3];
           if(k1 >= k2 || k2 >= k3 || k3 > k4)
                   oops("H0(25): Bad order.");
           N = (int) parms[4];
           if(m != 4) oops("H0: m ~= 4");

           noij = 0;
           for(i=1; i<=N; ++i) noij += log((double)i);
           for(i=1; i<=(k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k2-k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k3-k2-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k4-k3-1); ++i) noij -= log((double)i);
           for(i=1; i<=(N-k4); ++i) noij -= log((double)i);

           for(i=0; i<n; ++i)  {
             lp[i] = noij
                  + (k1-1) * ldiff(0,-t[i]/2)
                  + (k2-k1-1) * ldiff(-t[i]/2,-t[i+n]/2)
                  + (k3-k2-1) * ldiff(-t[i+n]/2,-t[i+2*n]/2)
                  + (k4-k3-1) * ldiff(-t[i+2*n]/2,-t[i+3*n]/2)
                  + (N-k4) * (-t[i+3*n]/2)
                  + ls - t[i+3*n]/2
                  + ls - t[i+2*n]/2
                  + ls - t[i+n]/2
                  + ls - t[i]/2;
           }
       }
       break;
       case 29:
       {
           int i,k1,k2,k3,k4,k5,N;
           double noij;
           double ls = log(0.5);
           k1 = (int) parms[0];
           k2 = (int) parms[1];
           k3 = (int) parms[2];
           k4 = (int) parms[3];
           k5 = (int) parms[4];
           if(k1 >= k2 || k2 >= k3 || k3 >= k4 ||  k4 >= k5 )
                   oops("H0(29): Bad order.");
           N = (int) parms[5];
           if(m != 5) oops("H0: m ~= 5");

           noij = 0;
           for(i=1; i<=N; ++i) noij += log((double)i);
           for(i=1; i<=(k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k2-k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k3-k2-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k4-k3-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k5-k4-1); ++i) noij -= log((double)i);
           for(i=1; i<=(N-k5); ++i) noij -= log((double)i);

           for(i=0; i<n; ++i)  {
             lp[i] = noij
                  + (k1-1) * ldiff(0,-t[i]/2)
                  + (k2-k1-1) * ldiff(-t[i]/2,-t[i+n]/2)
                  + (k3-k2-1) * ldiff(-t[i+n]/2,-t[i+2*n]/2)
                  + (k4-k3-1) * ldiff(-t[i+2*n]/2,-t[i+3*n]/2)
                  + (k5-k4-1) * ldiff(-t[i+3*n]/2,-t[i+4*n]/2)
                  + (N-k5) * (-t[i+4*n]/2)
                  + ls - t[i+4*n]/2
                  + ls - t[i+3*n]/2
                  + ls - t[i+2*n]/2
                  + ls - t[i+n]/2
                  + ls - t[i]/2;
           }
       }
       break;


       #define MAXM 20
       /* Order stats for exponential
       */
       case 299:
       {
           int i,k[MAXM],N,j,nindex;
           double noij;
           double ls = log(0.5);
           nindex = (int) parms[0];
           if(m != nindex) oops("Bad inputs");
           if(nindex<1 || nindex>MAXM) oops("bad number of variables");
           for(i=0; i<nindex; ++i) k[i]= (int)parms[1+i];
           N = (int) parms[1+nindex];
           for(i=0; i<nindex-1; ++i) {
              if(k[i] >= k[i+1]) oops("H0(299): Bad order.");
           }

           noij = 0;
           for(i=1; i<=N; ++i) noij += log((double)i);
           for(i=1; i<=(k[0]-1); ++i) noij -= log((double)i);
           for(j=1; j<nindex; ++j) {
             for(i=1; i<=(k[j]-k[j-1]-1); ++i) noij -= log((double)i);
           }
           for(i=1; i<=(N-k[nindex-1]); ++i) noij -= log((double)i);

           for(i=0; i<n; ++i)  {
             lp[i] = noij + (k[0]-1) * ldiff(0,-t[i]/2)
                  + (N-k[nindex-1]) * (-t[i+(nindex-1)*n]/2);
             for(j=1; j<nindex; ++j) {
               lp[i] +=  (k[j]-k[j-1]-1)*ldiff(-t[i+n*(j-1)]/2,-t[i+j*n]/2);
             }
             for(j=0; j<nindex; ++j) {
               lp[i] +=  ls - t[i+n*j]/2;
             }
           }
       }
       break;

/* same as 299, but for chi(1), i.e. abs(randn)
*/
       case 300:
       {
           int i,k[MAXM],N,j,nindex;
           double noij;
           double ls = log(sqrt(2/M_PI)),s2 = sqrt(2.0);
           nindex = (int) parms[0];
           if(m != nindex) oops("Bad inputs");
           if(nindex<1 || nindex>MAXM) oops("bad number of variables");
           for(i=0; i<nindex; ++i) k[i]= (int)parms[1+i];
           N = (int) parms[1+nindex];
           for(i=0; i<nindex-1; ++i) {
              if(k[i] >= k[i+1]) oops("H0(300): Bad order.");
           }

           noij = 0;
           for(i=1; i<=N; ++i) noij += log((double)i);
           for(i=1; i<=(k[0]-1); ++i) noij -= log((double)i);
           for(j=1; j<nindex; ++j) {
             for(i=1; i<=(k[j]-k[j-1]-1); ++i) noij -= log((double)i);
           }
           for(i=1; i<=(N-k[nindex-1]); ++i) noij -= log((double)i);

           for(i=0; i<n; ++i)  {
             lp[i] = noij + (k[0]-1) * lerf(t[i]/s2)
                  + (N-k[nindex-1]) * lerfc(t[i+(nindex-1)*n]/s2);
             for(j=1; j<nindex; ++j) {
               lp[i] +=  (k[j]-k[j-1]-1)*dlerf(t[i+n*j]/s2,t[i+(j-1)*n]/s2);
             }
             for(j=0; j<nindex; ++j) {
               lp[i] +=  ls - t[i+n*j]*t[i+n*j]/2;
             }
           }
       }
       break;
 
       
       case 56:
       {
           int i,k1,k2,k3,k4,k5,N;
           double s2 = sqrt(2.0),noij;
           double ls = log(sqrt(2/M_PI));
           k1 = (int) parms[0];
           k2 = (int) parms[1];
           k3 = (int) parms[2];
           k4 = (int) parms[3];
           k5 = (int) parms[4];
           if(k1 >= k2 || k2 >= k3 || k3 > k4 || k4 > k5)
                   oops("H0(56): Bad order.");

           N = (int) parms[5];
           if(m != 5) oops("H0: m ~= 5");

           noij = 0;
           for(i=1; i<=N; ++i) noij += log((double)i);
           for(i=1; i<=(k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k2-k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k3-k2-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k4-k3-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k5-k4-1); ++i) noij -= log((double)i);
           for(i=1; i<=(N-k5); ++i) noij -= log((double)i);

           for(i=0; i<n; ++i)  {
             lp[i] = noij
                  + (k1-1) * lerf(t[i]/s2)
                  + (k2-k1-1) * dlerf(t[i+n]/s2,t[i]/s2 )
                  + (k3-k2-1) * dlerf(t[i+2*n]/s2,t[i+n]/s2 )
                  + (k4-k3-1) * dlerf(t[i+3*n]/s2,t[i+2*n]/s2 )
                  + (k5-k4-1) * dlerf(t[i+4*n]/s2,t[i+3*n]/s2 )
                  + (N-k5) * lerfc(t[i+4*n]/s2)
                  + ls - t[i+4*n]*t[i+4*n]/2
                  + ls - t[i+3*n]*t[i+3*n]/2
                  + ls - t[i+2*n]*t[i+2*n]/2
                  + ls - t[i+n]*t[i+n]/2
                  + ls - t[i]*t[i]/2;
           }
       }
       break;

       case 52:
       {
           int i,k1,k2,k3,k4,N;
           double s2 = sqrt(2.0),noij;
           double ls = log(sqrt(2/M_PI));
           k1 = (int) parms[0];
           k2 = (int) parms[1];
           k3 = (int) parms[2];
           k4 = (int) parms[3];
           if(k1 >= k2 || k2 >= k3 || k3 > k4)
                   oops("H0(52): Bad order.");

           N = (int) parms[4];
           if(m != 4) oops("H0: m ~= 4");


           noij = 0;
           for(i=1; i<=N; ++i) noij += log((double)i);
           for(i=1; i<=(k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k2-k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k3-k2-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k4-k3-1); ++i) noij -= log((double)i);
           for(i=1; i<=(N-k4); ++i) noij -= log((double)i);

           for(i=0; i<n; ++i)  {
             lp[i] = noij
                  + (k1-1) * lerf(t[i]/s2)
                  + (k2-k1-1) * dlerf(t[i+n]/s2,t[i]/s2 )
                  + (k3-k2-1) * dlerf(t[i+2*n]/s2,t[i+n]/s2 )
                  + (k4-k3-1) * dlerf(t[i+3*n]/s2,t[i+2*n]/s2 )
                  + (N-k4) * lerfc(t[i+3*n]/s2)
                  + ls - t[i+3*n]*t[i+3*n]/2
                  + ls - t[i+2*n]*t[i+2*n]/2
                  + ls - t[i+n]*t[i+n]/2
                  + ls - t[i]*t[i]/2;
           }
       }
       break;
       case 13:
       {
           int i,k1,k2,k3,N;
           double s2 = sqrt(2.0),noij;
           double ls = log(sqrt(2/M_PI));
           k1 = (int) parms[0];
           k2 = (int) parms[1];
           k3 = (int) parms[2];
           if(k1 >= k2 || k2 >= k3) oops("H0(13): Bad order.");
           N = (int) parms[3];
           if(m != 3) oops("H0: m ~= 3");

           noij = 0;
           for(i=1; i<=N; ++i) noij += log((double)i);
           for(i=1; i<=(k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k2-k1-1); ++i) noij -= log((double)i);
           for(i=1; i<=(k3-k2-1); ++i) noij -= log((double)i);
           for(i=1; i<=(N-k3); ++i) noij -= log((double)i);

           for(i=0; i<n; ++i)  {
             lp[i] = noij
                  + (k1-1) * lerf(t[i]/s2)
                  + (k2-k1-1) * dlerf(t[i+n]/s2,t[i]/s2 )
                  + (k3-k2-1) * dlerf(t[i+2*n]/s2,t[i+n]/s2 )
                  + (N-k3) * lerfc(t[i+2*n]/s2)
                  + ls - t[i+2*n]*t[i+2*n]/2
                  + ls - t[i+n]*t[i+n]/2
                  + ls - t[i]*t[i]/2;
           }
       }
       break;

       case 10:
       if(m != 2) oops("H0: m ~= 2");
       {
           int i;
           for(i=0; i<2*n; ++i) t[i] = exp(t[i]/2);
           h0( t, n, m, 2, parms, parmsize, lp, ic, n_ic);

           for(i=0; i<n; ++i) lp[i]  +=
               - 2*log(2.0) + log(t[i]) + log(t[i+n]);
       }
       break;

       case 6:
       {
          int N= (int) parms[0], i;
          double r=parms[1];

          for (i=0; i<n; ++i) {
              lp[i]= -gammaln(N/2.0)-(N/2.0)*log(2*r)+t[i]*(N/2.0)
                     -exp(t[i])/(2*r);
          }
       }
       break;

       case 66:
       {
          int N, i;
          double r=parms[0];

          for (i=0; i<n; ++i) {
              N=(int)t[i+n];
              lp[i]= -gammaln(N/2.0)-(N/2.0)*log(2*r)+t[i]*(N/2.0)
                     -exp(t[i])/(2*r);
          }
       }
       break;

       case 11:
       /*  Reflection coefficients,the asymptotic PDF (for large N) */
       {
          int N= (int) parms[0],P=m, n_even, n_odd, ii, i;
          double c_odd , c_even, p, K[MAX_DIM];

          c_odd = gammaln(N/2.0)  -.5*log(M_PI) - gammaln(.5*(N-1));
          c_even = gammaln(N+1.0) - N*log(2.0)  - gammaln(.5*(N-1))
                      - gammaln(.5*(N+3));

          n_even =  P/2;
          n_odd  =  (P+1)/2;

          for (ii=0; ii<n; ++ii) {
              for(i=0; i<m; ++i) K[i] = t[ii+n*i];
              p=0;
              for(i=0; i<n_even; ++i) {
                 p=p+c_even+2*log(1+K[1+2*i])+ .5*(N-3)*log(1-K[1+2*i]*K[1+2*i]);
              }
              for(i=0; i<n_odd; ++i) {
                 p=p+c_odd+log(1+K[2*i]) + (N-3.0)/2 * log(1-K[2*i]*K[2*i]);
              }
              lp[ii]=p;
          }
       }
       break;

       case 51:
       {
          int  i, j;
          double jac, *pt;
          double *jacobian = (double *) calloc(n,sizeof(double));
	  CST_ASSERT(jacobian, "");

          /* Transform reflection coefs */
          for(i=0; i<n; ++i) {
             pt = &t[i];
             jac=0;
             for(j=0; j<m; ++j) {
                *pt = (1-exp(*pt))/(1+exp(*pt));
                jac -=  log(2.0/fabs((*pt)*(*pt)-1));
                pt += n;
             }
             jacobian[i] = jac;
          }
          h0( t, n, m, 11, parms, parmsize, lp, ic, n_ic);
          for(i=0; i<n; ++i) lp[i]  += jacobian[i];
          free(jacobian);
       }
       break;

       case 65:
       {
          int  i, j, P=m-1;
          double jac, pt[MAX_DIM];
          double tparm;

          /* Transform reflection coefs */
          for(i=0; i<n; ++i) {
             /* Get a row */
             for(j=0; j<P; ++j) pt[j] = t[i+j*n];

             /* Transform and get jacobian */
             jac=0;
             for(j=0; j<P; ++j) {
                pt[j] = (1-exp(pt[j]))/(1+exp(pt[j]));
                jac -=  log(2.0/fabs((pt[j])*(pt[j])-1));
             }
             tparm = t[i+P*n];
             h0( pt, 1, P, 11, &tparm, 1, &lp[i], ic, n_ic);
             lp[i] += jac;
          }
       }
       break;

       case 33:
       if(m != 4) oops("H0: m ~= 4");
       {
           int i;
           double * lp2;

           /*
              Compute type 37 on first element
              input parms are [k1 N1 i2 j2 k2 N2]
           */
           h0( t, n, 1, 37, parms, 2, lp, ic, n_ic);

           /*
             Compute type 4 on remaining elements
           */
           lp2 = (double *) calloc(n,sizeof(double));
           if(lp2==0) oops("Cannot allocate tcopy");
           h0( t+n, n, 3, 4, parms+2, 4, lp2, ic, n_ic);

           /*
            Add the results
           */
           for(i=0; i<n; ++i) lp[i] += lp2[i];
           free(lp2);

       }
       break;

       case 34:
       if(m != 4) oops("H0: m ~= 4");
       {
           int i;
           for(i=0; i<4*n; ++i) t[i] = exp(t[i]);
           h0( t, n, m, 33, parms, parmsize, lp, ic, n_ic);
           for(i=0; i<n; ++i) lp[i]  += log(t[i]) + log(t[i+n])
                     + log(t[i+2*n]) + log(t[i+3*n]);
       }
       break;

       case 35:
       if(m != 4) oops("H0: m ~= 4");
       {
           int i;
           for(i=0; i<n; ++i) {
                   t[i+n] += t[i];
                   t[i+2*n] += t[i];
                   t[i+3*n] += t[i];
           }
           h0( t, n, m, 34, parms, parmsize, lp, ic, n_ic);
       }
       break;

       case 36:
       if(m != 3) oops("H0: m ~= 3");
       integr_M( 4, n, 35, t, lp , parms, parmsize, ic, n_ic) ;
       break;

       case 42:
       if(m != 5) oops("H0: m ~= 5");
       {
           int i;
           double * lp2;

           /*
              Compute type 37 on first element
              input parms are [k1 N1 i2 j2 k2 N2]
           */
           h0( t, n, 1, 37, parms, 2, lp, ic, n_ic);

           /*
             Compute type 25 on remaining elements
           */
           lp2 = (double *) calloc(n,sizeof(double));
           if(lp2==0) oops("Cannot allocate tcopy");
           h0( t+n, n, 4, 25, parms+2, 4, lp2, ic, n_ic);

           /*
            Add the results
           */
           for(i=0; i<n; ++i) lp[i] += lp2[i];
           free(lp2);

       }
       break;

       case 43:
       if(m != 5) oops("H0: m ~= 5");
       {
           int i;
           for(i=0; i<m*n; ++i) t[i] = exp(t[i]);
           h0( t, n, m, 42, parms, parmsize, lp, ic, n_ic);
           for(i=0; i<n; ++i) lp[i]  += log(t[i]) + log(t[i+n])
                     + log(t[i+2*n]) + log(t[i+3*n]) +log(t[i+4*n]) ;
       }
       break;

       case 44:
       if(m != 5) oops("H0: m ~= 5");
       {
           int i;
           for(i=0; i<n; ++i) {
                   t[i+n] += t[i];
                   t[i+2*n] += t[i];
                   t[i+3*n] += t[i];
                   t[i+4*n] += t[i];
           }
           h0( t, n, m, 43, parms, parmsize, lp, ic, n_ic);
       }
       break;

       case 45:
       if(m != 4) oops("H0: m ~= 4");
       integr_M( 5, n, 44, t, lp , parms, parmsize, ic, n_ic) ;
       break;

       case 46:
       if(m != 3) oops("H0: m ~= 3");
       {
           int i;
           double * lp2;

           lp2 = (double *) calloc(n,sizeof(double));
           if(lp2==0) oops("Cannot allocate tcopy");

           /*
              Compute type 37 on each element
              input parms are [i1 N1 j1 N2 k1 N3]
           */
           h0( t, n, 1, 37, parms, 2, lp, ic, n_ic);

           h0( t+n, n, 1, 37, parms+2, 2, lp2, ic, n_ic);
           for(i=0; i<n; ++i) lp[i] += lp2[i];
           h0( t+2*n, n, 1, 37, parms+4, 2, lp2, ic, n_ic);
           for(i=0; i<n; ++i) lp[i] += lp2[i];

           free(lp2);
       }
       break;

       case 47:
       if(m != 3) oops("H0: m ~= 3");
       {
           int i;
           for(i=0; i<3*n; ++i) t[i] = exp(t[i]);
           h0( t, n, m, 46, parms, parmsize, lp, ic, n_ic);
           for(i=0; i<n; ++i) lp[i]  += log(t[i]) + log(t[i+n])
                     + log(t[i+2*n]);
       }
       break;

       case 48:
       if(m != 3) oops("H0: m ~= 3");
       {
           int i;
           for(i=0; i<n; ++i) {
                   t[i+n] += t[i];
                   t[i+2*n] += t[i];
           }
           h0( t, n, m, 47, parms, parmsize, lp, ic, n_ic);
       }
       break;

       case 49:
       if(m != 2) oops("H0: m ~= 2");
       integr_M( 3, n, 48, t, lp , parms, parmsize, ic, n_ic) ;
       break;

       case 38:
       if(m != 3) oops("H0: m ~= 3");
       {
           int i;
           double * lp2;

           /*
              Compute type 37 on first element
              input parms are [k1 N1 i2 j2 k2 N2]
           */
           h0( t, n, 1, 37, parms, 2, lp, ic, n_ic);

           /*
             Compute type 3 on remaining elements
           */
           lp2 = (double *) calloc(n,sizeof(double));
           if(lp2==0) oops("Cannot allocate tcopy");
           h0( t+n, n, 2, 3, parms+2, 4, lp2, ic, n_ic);

           /*
            Add the results
           */
           for(i=0; i<n; ++i) lp[i] += lp2[i];
           free(lp2);

       }
       break;

       case 39:
       if(m != 3) oops("H0: m ~= 3");
       {
           int i;
           for(i=0; i<3*n; ++i) t[i] = exp(t[i]);
           h0( t, n, m, 38, parms, parmsize, lp, ic, n_ic);
           for(i=0; i<n; ++i) lp[i]  += log(t[i]) + log(t[i+n])
                     + log(t[i+2*n]);
       }
       break;

       case 40:
       if(m != 3) oops("H0: m ~= 3");
       {
           int i;
           for(i=0; i<n; ++i) {
                   t[i+n] += t[i];
                   t[i+2*n] += t[i];
           }
           h0( t, n, m, 39, parms, parmsize, lp, ic, n_ic);
       }
       break;

       case 41:
       if(m != 2) oops("H0: m ~= 2");
       integr_M( 3, n, 40, t, lp , parms, parmsize, ic, n_ic) ;
       break;

       case 19:
       if(m != 2) oops("H0: m ~= 2");
       {
           int i;
           for(i=0; i<2*n; ++i) t[i] = exp(t[i]);
           h0( t, n, m, 3, parms, parmsize, lp, ic, n_ic);
           for(i=0; i<n; ++i) lp[i]  += log(t[i]) + log(t[i+n]);
       }
       break;

       case 20:
       if(m != 3) oops("H0: m ~= 3");
       {
           int i;
           for(i=0; i<3*n; ++i) t[i] = exp(t[i]);
           h0( t, n, m, 4, parms, parmsize,lp, ic, n_ic);
           for(i=0; i<n; ++i) lp[i]  += log(t[i]) + log(t[i+n]) +
                                 log(t[i+2*n]);
       }
       break;

       case 26:
       if(m != 4) oops("H0: m ~= 4");
       {
           int i;
           for(i=0; i<4*n; ++i) t[i] = exp(t[i]);
           h0( t, n, m, 25, parms, parmsize,lp, ic, n_ic);
           for(i=0; i<n; ++i) lp[i]  += log(t[i]) + log(t[i+n]) +
                                 log(t[i+2*n]) + log(t[i+3*n]);
       }
       break;

       case 57:
       if(m != 5) oops("H0: m ~= 5");
       {
           int i;
           for(i=0; i<5*n; ++i) t[i] = exp(t[i]/2);
           h0( t, n, m, 56, parms, parmsize,lp, ic, n_ic);
           for(i=0; i<n; ++i) lp[i]  += -5.0*log(2.0) +
                                 log(t[i]) + log(t[i+n]) +
                                 log(t[i+2*n]) + log(t[i+3*n]) +
                                 log(t[i+4*n]);
       }
       break;

       case 53:
       if(m != 4) oops("H0: m ~= 4");
       {
           int i;
           for(i=0; i<4*n; ++i) t[i] = exp(t[i]/2);
           h0( t, n, m, 52, parms, parmsize, lp, ic, n_ic);
           for(i=0; i<n; ++i) lp[i]  += -4.0*log(2.0) +
                                 log(t[i]) + log(t[i+n]) +
                                 log(t[i+2*n]) + log(t[i+3*n]);
       }
       break;

       case 30:
       if(m != 5) oops("H0: m ~= 5");
       {
           int i;
           for(i=0; i<5*n; ++i) t[i] = exp(t[i]);
           h0( t, n, m, 29, parms, parmsize, lp, ic, n_ic);
           for(i=0; i<n; ++i) lp[i]  += log(t[i]) + log(t[i+n]) +
                        log(t[i+2*n]) + log(t[i+3*n]) + log(t[i+4*n]);
       }
       break;

       case 14:
       if(m != 3) oops("H0: m ~= 3");
       {
           int i;
           for(i=0; i<3*n; ++i) t[i] = exp(t[i]/2);
           h0( t, n, m, 13, parms, parmsize, lp, ic, n_ic);
           for(i=0; i<n; ++i) lp[i]  +=
               - 3*log(2.0) + log(t[i]) + log(t[i+n]) + log(t[i+2*n]);
       }
       break;

       case 21:
       if(m != 2) oops("H0: m ~= 2");
       {
           int i;
           for(i=0; i<n; ++i) t[i+n] += t[i];
           h0( t, n, m, 19, parms, parmsize, lp, ic, n_ic);
       }
       break;

       case 22:
       if(m != 3) oops("H0: m ~= 3");
       {
           int i;
           for(i=0; i<n; ++i) {
                   t[i+n] += t[i];
                   t[i+2*n] += t[i];
           }
           h0( t, n, m, 20, parms, parmsize, lp, ic, n_ic);
       }
       break;

       case 27:
       if(m != 4) oops("H0: m ~= 4");
       {
           int i;
           for(i=0; i<n; ++i) {
                   t[i+n] += t[i];
                   t[i+2*n] += t[i];
                   t[i+3*n] += t[i];
           }
           h0( t, n, m, 26, parms, parmsize, lp, ic, n_ic);
       }
       break;

       case 31:
       if(m != 5) oops("H0: m ~= 5");
       {
           int i;
           for(i=0; i<n; ++i) {
                   t[i+n] += t[i];
                   t[i+2*n] += t[i];
                   t[i+3*n] += t[i];
                   t[i+4*n] += t[i];
           }
           h0( t, n, m, 30, parms, parmsize, lp, ic, n_ic);
       }
       break;



       case 16:
       if(m != 2) oops("H0: m ~= 2");
       {
           int i;
           for(i=0; i<n; ++i) t[i+n] += t[i];
           h0( t, n, m, 10, parms, parmsize, lp, ic, n_ic);
       }
       break;

       case 15:
       if(m != 3) oops("H0: m ~= 3");
       {
           int i;
           for(i=0; i<n; ++i) t[i+n] += t[i];
           for(i=0; i<n; ++i) t[i+2*n] += t[i];
           h0( t, n, m, 14, parms, parmsize, lp, ic, n_ic);
       }
       break;

       case 17:
       if(m != 1) oops("H0: m ~= 1");
       integr_M( 2,n, 16, t , lp, parms, parmsize, ic, n_ic);
       break;

       case 23:
       if(m != 1) oops("H0: m ~= 1");
       integr_M( 2,n, 21, t , lp, parms, parmsize, ic, n_ic);
       break;

       case 18:
       if(m != 2) oops("H0: m ~= 2");
       integr_M( 3, n, 15, t, lp , parms, parmsize, ic, n_ic) ;
       break;

       case 24:
       if(m != 2) oops("H0: m ~= 2");
       integr_M( 3, n, 22, t, lp , parms, parmsize, ic, n_ic) ;
       break;

       case 28:
       if(m != 3) oops("H0: m ~= 3");
       integr_M( 4, n, 27, t, lp , parms, parmsize, ic, n_ic) ;
       break;

       case 32:
       if(m != 4) oops("H0: m ~= 4");
       integr_M( 5, n, 31, t, lp , parms, parmsize, ic, n_ic) ;
       break;

       case 62:
       {
          int P=m-4;
          int i,j;
          double *K = t, *r0 = &t[n*P], *rmax=&t[n*(P+1)], *imax=&t[n*(P+2)];
          double *N = &t[n*(P+3)];
          double *jacobian = (double *) calloc(n,sizeof(double));
          double sum, partmp[MAX_DIM+2];
          double ktmp[MAX_DIM];
          double rtmp[MAX_DIM+2];
          double *R = (double *) calloc(n*(P+2),sizeof(double));

          if(jacobian==0) oops("H0: calloc");
          if(R==0) oops("H0: calloc");
          if(parmsize != 1) oops("Bad parmsize");


          if(P <=0) oops("H0: P<= 0");

          /*  Undo the log((1-K)./(1+K)) transformation and find Jacobian.
          */
          for(i=0; i<P*n; ++i) K[i] = (1-exp(K[i]))/(1+exp(K[i]));
          for(i=0; i<n; ++i) {
             for(sum=j=0; j<P; ++j) sum -=  log(2.0/fabs(K[i+j*n]*K[i+j*n]-1)) ;
             jacobian[i] = sum;
          }

          /* undo log(rmax) and compute jacobian
          */
          for(i=0; i<n; ++i) jacobian[i] += rmax[i], rmax[i] = exp(rmax[i]) ;

          /*  undo log(r0) and compute Jacobian
          */
          for(i=0; i<n; ++i) jacobian[i] += r0[i], r0[i] = exp(r0[i]) ;

          /* Convert reflection coefs to ACF
           and compute the Jacobian */
          for(i=0; i<n; ++i) {
             for(j=0; j<P; ++j) ktmp[j] = K[i+n*j];
             rc2ac( ktmp, P, r0[i], rtmp);
             for(j=0; j<=P; ++j) R[i+n*j] = rtmp[j];
          }
          for(i=0; i<n; ++i) {
            for(j=1; j<=(P-1); ++j) {
                  jacobian[i] +=  (P-j)*log(1-K[i+n*(j-1)]*K[i+n*(j-1)]);
            }
          }

          for(i=0; i<n; ++i) R[i+n*(P+1)] = rmax[i];
          for(i=0; i<n; ++i) jacobian[i] += P * log(r0[i]);

          for(i=0; i<n; ++i) {
              for(j=0; j<P+2; ++j) rtmp[j] = R[i+n*j];
              partmp[0]=N[i];
              for(j=0; j<P+1; ++j) partmp[j+1] = j+1;
              partmp[P+2]=imax[i];
              h0_acf_spa( rtmp, 1, P+2, partmp, P+3, &lp[i], ic, n_ic);
              lp[i] += jacobian[i];
          }
          free(R);
          free(jacobian);
       }
       break;

       default:
      printf("Bad type\n");
       break;
    }
    if(debug) printf("Type %d, lp=%e\n",type,lp[0]);
    return;
}


void h0_arbitrary_spa (double t[], int n, int m, double parms[],
  int parmsize, double lp[], double **ic, int *n_ic, double *A)
{
  /* The non-contiguous ACF estimates (scaled by 2N) using FFT method,
   * PDF using SPA with no correction terms.
   * t is a subset of r=2*real(ifft(abs(fft(x)).^2));
   * indexes in range [1, n/2+1]
   */

  int N = (int) parms[0];
  double ttmp[MAX_DIM];
  double lambda[MAX_DIM];
  int i;
  int j;

  if(parmsize != 1) oops("h0_arbitrary_spa: parmsize  1");
  if(m > MAX_DIM) oops("h0_arbitrary_spa: m too big");

  if(*ic == 0) {
     *ic = (double *) calloc(m,sizeof(double));
     CST_ASSERT(ic, "");
     for(j=0; j<m; ++j) lambda[j]=0;
  } else {
     for(j=0; j<m; ++j) lambda[j]= *(*ic + j);
  }

  for(i=0; i<n; ++i) {
     for(j=0; j<m; ++j) ttmp[j] = t[i+j*n];
     get_lam3(ttmp,m,0,N,lambda, &lp[i], A);
  }

  /* Store ic's */
  for(j=0; j<m; ++j) *(*ic + j) = lambda[j];
  *n_ic = m;
}

void
h0_acf_spa (double t[], int n, int m, double parms[],
  int parmsize, double lp[], double **ic, int *n_ic)
{
  /* The non-contiguous ACF estimates (scaled by 2N) using FFT method,
   * PDF using SPA with no correction terms.
   * t is a subset of r=2*real(ifft(abs(fft(x)).^2));
   * indexes in range [1, n/2+1]
   */

  int N = (int) parms[0];
  double *indexes = &parms[1];
  double ttmp[MAX_DIM];
  double lambda[MAX_DIM];
  int i;
  int j;

  if(parmsize != m+1) oops("h0_acf_spa: parmsize != m + 1");
  if(m > MAX_DIM) oops("h0_acf_spa: m too big");

  if(*ic == 0) {
     *ic = (double *) calloc(m,sizeof(double));
     CST_ASSERT(ic, "");
     for(j=0; j<m; ++j) lambda[j]=0;
  } else {
     for(j=0; j<m; ++j) lambda[j]= *(*ic + j);
  }

  for(i=0; i<n; ++i) {
     for(j=0; j<m; ++j) ttmp[j] = t[i+j*n];
     get_lam2(ttmp,m,0,N,indexes,lambda, &lp[i]);
  }

  /* Store ic's */
  for(j=0; j<m; ++j) *(*ic + j) = lambda[j];
  *n_ic = m;
}

#ifdef MCOS
double erf( double x)
{
  fprintf(stderr, "erf not implemented\n");
  exit(-1);
  return x;
}

double erfc( double x)
{
  fprintf(stderr, "erfc not implemented\n");
  exit(-1);
  return x;
}
#endif

/* log ( erf(x))  */
double lerf( double x) {
    double y;


        if( x < 1e-8) {
            y = log(2/sqrt(M_PI)) + log(x);
        } else if( x >= 1e-8 && x < 4) {
            y = log(erf(x));
        } else {
            y = -erfc(x);
        }
        if(isnan(y))  oops("H0: nan in lerf");
/*
printf("lerf(%e)=%e\n",x,y);
*/
        return(y);
}

/* log ( erfc(x))  */
double lerfc( double x) {
    double y;

        if( x < 1e-6) {
           y = -2/sqrt(M_PI) * x;
        } else if( x <= 10.0) {
           y = log(erfc(x));
        } else {
           y = -log(x)-log(sqrt(M_PI))- x*x;
        }
/*
printf("lerfc(%e)=%e\n",x,y);
*/
        return(y);
}

/*
  returns log(e^a - e^b)
   log( exp(a) - exp(b) )   =      log( (1-exp(b-a)) * exp(a) )
                            =      log( 1 - exp(b-a) ) + a
                            =      -exp(b-a) + a     LARGE |a-b|
*/
double ldiff( double a, double b) {
    double y;

        if( b > a)  oops("LDIFF: b > a");
        if( a==b ) {
           y = BAD;
        } else if( fabs(a-b) < 1e-8) {
           y = log( a-b ) + a;
        } else if( fabs(a-b) <= 100.0) {
           y = log(1-exp(b-a)) + a;
        } else {
           y = -exp(b-a) + a;
        }
        if(isnan(y))  oops("H0: nan in ldiff");
/*
printf("ldiff(%e,%e)=",a,b);
printf("%e\n",y);
*/
        return(y);
}


double testlog( double x ) {

     if(x > 0) {
        return(log(x));
     } else {
        return(BAD);
     }
}

/*
   %function [l,z] =lerfbig(x)
   % log ( erf(x))  = l * exp(z)
*/
double lerfbig(double x, double *z) {
    double l;
    *z=0;

        if( x < 1e-8) {
            l = log(2/sqrt(M_PI)) + log(x);
        } else if( x >= 1e-8 && x < 4) {
            l = log(erf(x));
        } else {
            /*
              % log(erf(x)) = log( 1 - erfc(x) ) ~= -erfc(x);
            */
        l = -1;
        *z = lerfc(x);
        }
        return(l);
}

/*
   %  y = log( erf(t1) - erf(t2) );
   % Need t1 > t2
   %  when t2 > 4, uses an approximation
*/
double dlerf( double t1, double t2) {
    double a,y=BAD,l1,l2,z1,z2;

    if(t1 <= t2) {
       y = BAD;
    } else {

       l1 = lerfbig(t1, &z1);
       l2 = lerfbig(t2, &z2);

       if( z1!=0.0 && z2==0.0 ) {
           y = ldiff(-exp(z1),l2);
       } else if( z1==0 && z2!=0) {
              oops("error 1 in dlerf");
       } else if( z1!=0 && z2!=0 ) {
           a = ldiff(z2,z1);
           if(a < -4) {
              y = a;
           } else {
              y = log(1-exp(-exp(a)))+exp(z1);
           }
       } else {
          y = ldiff(l1,l2);
       }
    }
/*
    printf("DLERF(%e,%e): %e\n",t1,t2,y);
*/
    return(y);
}


#define DEBUG2 0
void integr_M( int M, int n, int subclass, double t[], double lp[],
  double parms[], int parmsize, double **ic, int * n_ic )
{
           int i,j,m;
           double t2[10],ans,best,t0,sum,dx,tbest=0;

   for(i=0; i<n; ++i) {
       if(i && i%10==0) printf("%d of %d\n",i,n);
       /*
       for(m=0; m<M-1; ++m) {
              if(t[i+m] <= 0.0)  oops("INTEGR_M: data negative.");
       }
       */

       /*
         Start search
       */
       t0 =  10.0;
       t2[0] = t0;
       for(m=1; m<M; ++m) t2[m]=t[i+n*(m-1)];
       h0( t2, 1, M, subclass, parms, parmsize, &best, ic, n_ic);
       #if(DEBUG2)
          printf("starting at f(%f)=%e\n",t0,best);
     for(m=1; m<M; ++m) printf("%e\n", t[i+n*(m-1)]);
       #endif


       /*
         Decide if we neeed to go up or down
       */
       dx = 0.4;
       t2[0] = t0+dx;
       for(m=1; m<M; ++m) t2[m]=t[i+n*(m-1)];
       h0( t2, 1, M, subclass, parms, parmsize, &ans, ic, n_ic);
       if(ans < best) {
            dx = -.4;
       } else if(ans > best) {
            dx = 0.4;
       } else {
           oops("INTEGR_M: can not find direction.");
       }



       /*
         Search for maximum
       */
        for(j=0; j<1000; ++j) {
            t2[0] = t0;
            for(m=1; m<M; ++m) t2[m]=t[i+n*(m-1)];
            h0( t2, 1, M, subclass, parms, parmsize, &ans, ic, n_ic);
            #if(DEBUG2)
               printf("searching f(%f)=%e\n",t0,ans);
            #endif
            if(ans < best) break;

            best=ans;
            tbest = t0;
            t0 += dx;
       }
       #if(DEBUG2)
          printf("max at f(%f)=%e\n",tbest,best);
       #endif


       if((j == 1000) | (j == 0)) oops("H0 can not find max.");

       /* Now integrate  upward
       */
       dx=.02;
       for(sum=0, t0= tbest; t0<tbest+40.0; t0+=dx) {
            t2[0] = t0;
            for(m=1; m<M; ++m) t2[m]=t[i+n*(m-1)];
            h0( t2, 1, M, subclass, parms, parmsize, &ans, ic, n_ic);
            sum += exp(ans-best);
            #if(DEBUG2)
              printf("going up f(%f)=%e\n",t0,ans);
            #endif
            if(exp(ans-best) < 1e-6) break;
       }
       if(t0 - tbest < 2*dx) oops("H0 can not find max up.");

       /* Now integrate  downward
       */
       for( t0= tbest-dx; t0>tbest-40.0; t0-=dx) {
            t2[0] = t0;
            for(m=1; m<M; ++m) t2[m]=t[i+n*(m-1)];
            h0( t2, 1, M, subclass, parms, parmsize, &ans, ic, n_ic);
            sum += exp(ans-best);
            #if(DEBUG2)
              printf("going down f(%f)=%e\n",t0,ans);
            #endif
            if(exp(ans-best) < 1e-6) break;
       }
       if(tbest-t0 < 3*dx) oops("H0 can not find max down.");
       lp[i] = log(sum*dx) + best;
   }
}


/* --------------------------- LEVUP.M --------------------------------
 * function [anxt,enxt]=levup(acur,knxt,ecur)
 * %LEVUP  One step forward Levinson recursion
 * %   Anxt=LEVUP(Acur,Knxt) returns the P+1'th order prediction polynomial,
 * %   Anxt based on the P'th order prediction polynomial, Acur, and the
 * %   P+1'th order reflection coefficient, Knxt.
 * %
 * %   [Anxt,Enxt]=LEVUP(Acur,Knxt,Ecur) returns the P+1'th order prediction
 * %   prediction error, Enxt based on the P'th order prediction error, Ecur.
 * %
 * %   See also LEVDOWN, LEVINSON, RLEVINSON.
 * 
 * %   References:  P. Stoica R. Moses, Introduction to Spectral Analysis
 * %                Prentice Hall, N.J., 1997, Chapter 3.
 * %
 * %   Author(s): A. Ramasubramanian,
 * %   Copyright (c) 1988-98 by The MathWorks, Inc.
 * %   $Revision: 1.2 $  $Date: 2015/02/17 19:43:07 $
 * 
 * if (nargout==2 & nargin<3)
 *    error('Too few input arguments');
 * end
 * 
 * % To convert to a column vector if not already so
 * acur = acur(:);
 * acur = acur(2:end);  % Drop the leading 1, it is not needed in the stepup
 * 
 * % Matrix formulation from Stoica is used to avoid looping
 * anxt = [acur;0]+knxt*conj([acur(end:-1:1);1]);
 * 
 * if nargin==3
 *   enxt = (1-knxt'.*knxt)*ecur;
 * end
 * 
 * anxt = [1;anxt];     % Append the one to make it a true polynomial
 * anxt = anxt.';       % Return the polynomial as a row vector
 * 
 * ----------------------------------------------------------- */

void levup(double *acur, int p, double knxt, double ecur, double *anxt, double
*enxt) {

    /*
     * input:  acur p+1.by.1 (has a leading 1)
     * input:  knxt 1.by.1
     * input:  ecur 1.by.1
     * output: anxt p+2.by.1 (has a leading 1)
     * output: enxt 1.by.1
    */

    int i;

    /* anxt = [acur;0]+knxt*conj([acur(end:-1:1);1]);
    */
    anxt[0]=1;
    anxt[p+1]=knxt;
    for(i=0; i<p; ++i) anxt[i+1]=acur[i+1]+knxt*acur[p-i];

    /* enxt = (1-knxt'.*knxt)*ecur;
       */
    *enxt = (1-knxt*knxt)*ecur;
}

/* ---------------------------- RC2POLY.M ----------------------
function [a,efinal]=rc2poly(kr,R0)
%RC2POLY Convert reflection coefficients to prediction polynomial.
%   A = RC2POLY(K) computes the prediction polynomial, A, based on the
%   reflection coefficients, K.
%
%   [A,Efinal] = RC2POLY(K,R0) returns the final prediction error, Efinal,
%   based on the zero lag autocorrelation, R0.
%
%   See also POLY2RC, RC2AC, AC2RC, AC2POLY, POLY2AC.

%   References: S. Kay, Modern Spectral Estimation,
%               Prentice Hall, N.J., 1987, Chapter 6.
%
%   Author(s): A. Ramasubramanian
%   Copyright (c) 1988-98 by The MathWorks, Inc.
%   $Revision: 1.2 $  $Date: 2015/02/17 19:43:07 $

% Initialize the recursion
kr = kr(:);               % Force kr to be a column vector.
p = length(kr);           % p is the order of the prediction polynomial.
a = [1 kr(1)];            % a is a true polynomial.

if (nargout == 2) & (nargin < 2),
    error('Zero lag autocorrelation, R0, not specified.');
end

% At this point nargin will be either 1 or 2
if nargin < 2,
    e0 = 0;  % Default value when e0 is not specified
else
    e0 = R0;
end
e(1) = e0.*(1-kr(1)'.*kr(1));

% Continue the recursion for k=2,3,...,p, where p is the order of the
% prediction polynomial.

for k = 2:p,
    [a,e(k)] = levup(a,kr(k),e(k-1));
end

efinal = e(end);

% [EOF] rc2poly.m
-------------------------------------------------------*/

void rc2poly(double *kr, int p, double R0, double *a, double *efinal) {

    /*
        input:  kr: p.by.1
        input:  R0: 1.by.1
        output: a:  p+1.by.1
        output: efinal:  1.by.1
    */

    double e0,e[MAX_DIM],eout,atmp[MAX_DIM+1];
    int i,k;

    if(p>MAX_DIM) oops("p > MAX_DIM");

    /* a = [1 kr(1)];            % a is a true polynomial.
    */
    a[0]=1; a[1]=kr[0];

    /* e0 = R0;
    */
    e0 =  R0;

    /* e(1) = e0.*(1-kr(1)'.*kr(1));
    */
    e[0] = e0 * (1-kr[0]*kr[0]);

    /*  Continue the recursion for k=2,3,...,p, where p is the order of the
        prediction polynomial.
        for k = 2:p,
            [a,e(k)] = levup(a,kr(k),e(k-1));
        end
    */

    for(k=1; k<p; ++k) {
         levup(a, k, kr[k], e[k-1], atmp, &eout);
         for(i=0; i<=(k+1); ++i) a[i] = atmp[i];
         e[k] = eout;
    }

    *efinal = e[p-1];
}


/* ------------------- LEVDOWN.M -----------------------
function [acur,ecur,knxt]=levdown(anxt,enxt)
%LEVDOWN  One step backward Levinson recursion
%   Acur=LEVDOWN(Anxt) returns the P'th order prediction polynomial,
%   Acur based on the P+1'th order prediction polynomial, Anxt.
%
%   [Acur,Ecur]=LEVDOWN(Anxt,Enxt) returns the P'th order prediction
%   error, Ecur, based on the P+1'th order prediction error, Enxt.
%
%   [Acur,Ecur,Knxt]=LEVDOWN(...) returns the P+1'th order reflection
%   coefficient, Knxt.
%
%
%   See also LEVUP, LEVINSON, RLEVINSON.

%   References: P. Stoica R. Moses, Introduction to Spectral Analysis
%               Prentice Hall, N.J., 1997, Chapter 3.
%
%   Author(s): A. Ramasubramanian
%   Copyright (c) 1988-98 by The MathWorks, Inc.
%   $Revision: 1.2 $  $Date: 2015/02/17 19:43:07 $

% Some preliminaries first
if nargout>=2 & nargin<2
   error('Insufficient number of input arguments');
end

% Convert to a column vector if not already so
anxt = anxt(:);
anxt = anxt(2:end);   % Drop the leading 1, it is not needed
                      % in the step down

% Extract the k+1'th reflection coefficient
knxt = anxt(end);
if knxt == 1.0,
   error(['At least one of the reflection coefficients is equal to one.',
sprintf('\n'), '
The algorithm fails for this case.']);
end

% A Matrix formulation from Stoica is used to avoid looping
acur = (anxt(1:end-1)-knxt*conj(anxt(end-1:-1:1)))/(1-abs(knxt)^2);

if nargin == 2
   ecur = enxt/(1-knxt'.*knxt);
end

acur = [1;acur];      % Append the one to make it a true polynomial
acur = acur.';        % Return the polynomial as a row vector

% [EOF] levdown.m
----------------------------------------------*/

void levdown( double *anxt, int p, double enxt, double *acur, double *ecur ) {

    int i;
    double knxt;
    /*
    input  anxt: p+1.by.1
    input  enxt: 1.by.1
    output acur: p.by.1
    output ecur: 1.by.1
    */

    /* % Extract the k+1'th reflection coefficient
    */
    knxt = anxt[p];

    if (knxt == 1.0) oops("knxt==1");

    /*  A Matrix formulation from Stoica is used to avoid looping
    acur = (anxt(1:end-1)-knxt*conj(anxt(end-1:-1:1)))/(1-abs(knxt)^2);
    */
    acur[0]=1;
    for(i=0; i<p-1; ++i) acur[i+1] = (anxt[i+1]-knxt*anxt[p-1-i])/(1-knxt*knxt);

    *ecur = enxt/(1-knxt*knxt);
}

/* ------------------------------ RLEVINSON ----------------

function [R,U,kr,e]=rlevinson(a,efinal)
%RLEVINSON  Reverse Levinson-Durbin Recursion.
%   R=RLEVINSON(A,Efinal) computes the autocorrelation coefficients, R based
%   on the prediction polynomial A and the final prediction error Efinal,
%   using the stepdown algorithm. A should be a minimum phase polynomial
%   and A(1) is assumed to be unity.
%
%   [R,U]=RLEVINSON(...) returns a (P+1)x(P+1) upper triangular matrix, U,
%   that holds the i'th order prediction polynomials Ai, i=1:P, where P
%   is the order of the input polynomial, A.
%
%   The format of this matrix U, is:
%
%         [ 1  a1(1)*  a2(2)* ..... aP(P)  * ]
%         [ 0  1       a2(1)* ..... aP(P-1)* ]
%   U  =  [ .................................]
%         [ 0  0       0      ..... 1        ]
%
%   from which the i'th order prediction polynomial can be extracted
%   using Ai=U(i+1:-1:1,i+1)'. The first row of U contains the
%   conjugates of the reflection coefficients, and the K's may be
%   extracted using, K=conj(U(1,2:end)).
%
%   [R,U,K]=RLEVINSON(...) returns the reflection coefficients in K.
%   [R,U,K,E]=RLEVINSON(...) returns the prediction error of descending
%   orders P,P-1,...,1 in the vector E.
%
%   See also LEVINSON.

%   References: [1] S. Kay, Modern Spectral Estimation,
%                   Prentice Hall, N.J., 1987, Chapter 6.
%               [2] P. Stoica R. Moses, Introduction to Spectral Analysis
%                   Prentice Hall, N.J., 1997, Chapter 3.
%
%   Author(s): A. Ramasubramanian
%   Copyright (c) 1988-98 by The MathWorks, Inc.
%   $Revision: 1.2 $  $Date: 2015/02/17 19:43:07 $

%   Some preliminaries first

a = a(:);                   % Convert to a column vector if not already so
if a(1)~=1,
   warning(['First coefficient of the prediction polynomial ' ...
            'was not unity.']);
   a = a/a(1);
end

p = length(a);

if p < 2
   error('Polynomial should have at least two coefficients');
end

U = zeros(p,p);             % This matrix will have the prediction polynomials
                            % of orders 1:p
U(:,p) = conj(a(end:-1:1)); % Prediction coefficients of order p

p = p-1;

% First we find the prediction coefficients of smaller orders and form the
% Matrix U

% Initialize the step down
e(p) = efinal;             % Prediction error of order p

% Step down
for k=p-1:-1:1
   [a,e(k)] = levdown(a,e(k+1));
   U(:,k+1) = [conj(a(end:-1:1).');zeros(p-k,1)];
end

e0 = e(1)/(1-abs(a(2)^2)); % Because a[1]=1 (true polynomial)
U(1,1) = 1;                % Prediction coefficient of zeroth order
kr = conj(U(1,2:end));     % The reflection coefficients
kr = kr.';                 % To make it into a column vector

% Once we have the matrix U and the prediction error at various orders, we can
% use this information to find the autocorrelation coefficients.

% Initialize recursion
k = 1;
R0 = e0;                   % To take care of the zero indexing problem
R(1) = -conj(U(1,2))*R0;   % R[1]=-a1[1]*R[0]

% Actual recursion
for k = 2:1:p
   R(k) = -sum(conj(U(k-1:-1:1,k)).*R(end:-1:1).')-kr(k)*e(k-1);
end

% Include R(0) and make it a column vector. Note the dot transpose

R = [R0 R].';

% [EOF] rlevinson.m
*/

void rlevinson(double *a, int p, double efinal, double *R) {

/*
    input a:      p+1.by.1
    input efinal: 1.by.1
    output R:     p+1.by.1
*/

    double U[(MAX_DIM+1)*(MAX_DIM+1)];
    double e[MAX_DIM], e0;
    double atmp[MAX_DIM],sum;
    double kr[MAX_DIM];
    int i,k,j,p1;

    p1=p+1;

     for(j=0; j<p1*p1; ++j) U[j]=0;
    if(a[0]!=1.0) oops("a[0]!=0");
    if(p < 2) oops("p < 2");
    if(p > MAX_DIM) oops("p > MAX_DIM");

    /* U(:,p) = conj(a(end:-1:1)); % Prediction coefficients of order p
    */
    for(i=0; i<p1; ++i) U[i+p1*(p1-1)] = a[p1-1-i];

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
        levdown(a,k+1,e[k],atmp,&e[k-1]);
        for(i=0; i<=k; ++i) a[i] = atmp[i];
        for(i=0; i<=k; ++i) U[i+p1*k] = a[k-i];
    }

    e0 = e[0]/(1-fabs(a[1]*a[1]));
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

    R[0] = e0;
    R[1] = -U[p1]*R[0];
    for (k=2; k<=p; ++k) {
       for (sum=0,i=k-2;  i>=0; --i) sum -= U[i + p1*(k-1)] *  R[i+1];
       R[k] = sum - kr[k-1] * e[k-2];
    }
}


/* ------------------------------ RC2AC --------------------
function R=rc2ac(k,R0)
%RC2AC  reflection coefficients to autocorrelation sequence.
%   R = RC2AC(K,R0) returns the autocorrelation sequence, R, based on the
%   reflection coefficients, K, and the zero lag autocorrelation, R0.
%   R is a vector that contains the auotcorrelation samples at lags
%   0,1,2,...,P, where P is the length of K.
%
%   See also AC2RC, POLY2AC, AC2POLY, POLY2RC, RC2POLY.

%   References: S. Kay, Modern Spectral Estimation,
%               Prentice Hall, N.J., 1987, Chapter 6.
%
%   Author(s): A. Ramasubramanian
%   Copyright (c) 1988-98 by The MathWorks, Inc.
%   $Revision: 1.2 $  $Date: 2015/02/17 19:43:07 $

[a,efinal] = rc2poly(k,R0);
R = rlevinson(a,efinal);

% [EOF] rc2ac.m
------------------------------------------------------------- */

void rc2ac( double *k, int p, double R0, double *r ) {
   /*
     input:  k:   p.by.1
     input:  R0:  1.by.1
     output: r:   p+1.by.1
   */

    double *a, efinal;

    a = (double *) calloc(p+1,sizeof(double));
    if(a==0) oops("Cannot allocate a");

    /*
        rc2poly( *kr, p, R0, *a, *efinal);
        input:  kr: p.by.1
        input:  R0: 1.by.1
        output: a:  p+1.by.1
        output: efinal:  1.by.1
    */
    rc2poly( k, p, R0, a, &efinal);
    rlevinson(a,p,efinal,r);
    free(a);
}

void make_a(double * indexes, int M, int N, double *A) {

  double *t=(double *) calloc((N/2+1),sizeof(double));
  int i,tn2=(N/2+1),j;

  CST_ASSERT(t, "");

  for(j=0; j<tn2; ++j) t[j] = j*2*M_PI/N;

  for(j=0,i=0; i<M; ++i) A[j+i*tn2]= cos(t[j] * (indexes[i]-1));
  for(j=N/2,i=0; i<M; ++i) A[j+i*tn2]= cos(t[j] * (indexes[i]-1));
  for(j=1; j<N/2; ++j) {
     for(i=0; i<M; ++i) A[j+i*tn2]=2 * cos(t[j] * (indexes[i]-1));
  }
  free(t);
}


double testd(double *d, int n) {
  double max;
  int i;

  if(d[0] >= .25 || d[n-1] >= .25 ) {
     return(  MAX(d[0],d[n-1]) - .25 );
  } else {
     max=d[1];
     for(i=2; i<n-1; ++i) if(d[i] > max) max=d[i];
     if( max >= .5) return(max - .5);
  }
  return(0.0);
}

double c0(double  v) {
  return(  -0.5 * log(1-4*v));
}

double c1(double  v) {
  return( -log(1-2*v));
}

double c0p(double  v) {
  return(2.0/(1-4*v));
}

double c1p(double  v) {
  return(2.0/(1-2*v));
}

double c0pp(double  v) {
  return(8.0/(1-4*v)/(1-4*v));
}

double c1pp(double  v) {
  return(4.0/(1-2*v)/(1-2*v));
}

double c2(double  v) {
  return(v*log(4.0)+gammaln(v+.5)-.5*log(M_PI));
}

double c2p(double  v) {
  return(log(4.0)+psiz(v+.5));
}

double c2pp(double  v) {
  return( psi1z(v+.5));
}

double c3(double  v) {
  return( v * log(2.0)+gammaln(v+1));
}

double c3p(double  v) {
  return( log(2.0)+psiz(v+1));
}

double c3pp(double  v) {
  return( psi1z(v+1));
}

void gradt(double *A, double *lam, int n, int m, double *d, double *grad,
    double *work) {

    /* d and work are length n
    */

    int i;

    (void) lam;	/* to avoid compiler warning */

    /* grad = ([c0p(d(1)); c1p(d(2:n-1)); c0p(d(n))]' * A)';
    */
    work[0] = c0p(d[0]);
    for(i=1; i<n-1; ++i) work[i] = c1p(d[i]);
    work[n-1] = c0p(d[n-1]);
    matlab_mul(grad, work, 1, n, A, n, m);
}





void bksb1(double a[], int n, double b[]) {

    int i,j;
    double sum;

    for (i=(n-1);i>=0;i--) {
        if(a[i*n+i] == 0) oops("bksb1 singular matrix");
        sum=b[i];
        for (j=i+1;j<n;j++) sum -= a[j+i*n]*b[j];
        b[i]=sum/a[i*n+i];
    }
}

void bksb2(double a[], int n, double b[]) {

    int i,j;
    double sum;

    for (i=0;i<n;i++) {
	CST_ASSERT(a[i*n+i] != 0.0, "bksb2 singular matrix");
        sum=b[i];
        for (j=0;j<i;j++) sum -= a[i+j*n]*b[j];
        b[i]=sum/a[i*n+i];
    }
}

double testlam(double *lam, double *A, int n, int m, double *d) {

    /* d = A * lam;
    */
    matlab_mul(d, A, n, m, lam, m, 1);

    return(testd(d,n));
}

/*  function [dt,ldeth] = hessn_solv(d,A,u)
  */
void hessn_solv(double *d, double *A, int n, int m,
      double *dt, double *ldeth, double *work, DATA_TYPE * Awork) {

    static double R[MAX_DIM*MAX_DIM];
    int i,j;

    if(Awork==0) oops("BAD alloc");

    /* del2 = [c0pp(d(1)); c1pp(d(2:n-1)); c0pp(d(n))]; del2=sqrt(del2);
    */
    work[0] = sqrt(c0pp(d[0]));
    for(i=1; i<n-1; ++i) work[i] = sqrt(c1pp(d[i]));
    work[n-1] = sqrt(c0pp(d[n-1]));

/*
    for(i=0; i<n; ++i) {
       for(j=0; j<m; ++j) {
           printf("%12.3f ", A[j*n+i]);
       }
       printf("\n");
    }
*/

    /* for i=1:m, A(:,i) = A(:,i) .* del2; end;
    */
    for(j=0; j<m; ++j) {
          for(i=0; i<n; ++i) Awork[j*n+i] = A[j*n+i] * work[i];
    }


    /* [q,A]=qr(A,0);   A=A(1:m,1:m);
    */
    qr_t(Awork, R, n, m);
/*
printf("R:\n");
print_matrix(R,m,m);
*/


    /*ldeth= 2 * log(det(A));
    */
    for(*ldeth=0,j=0; j<m; ++j) *ldeth += 2*log(R[j+m*j]);

    /* w=(u' / A)';
    */
/*
printf("u:\n");
print_matrix(dt,m,1);
*/
    bksb2(R, m, dt);
/*
printf("w:\n");
print_matrix(dt,m,1);
*/

    /*     dt = A \ w;
    */
    bksb1(R,m,dt);
/*
printf("dt:\n");
print_matrix(dt,m,1);
*/

}

#define MAXFAIL 100
#define MAXITER 2000

void get_lam2(double *t, int dim, int ceps ,int N, double *indexes, double *lambda,  double *lp){

/*
function [lam,p]=get_lam2(t,ceps,N,indexes);
%function [lam,p]=get_lam2(t,ceps,N,indexes);
%   Returns the log-PDF for non-contig. ACF (ceps=0)
%   or cepstrum (ceps=1).  Indexes are fro
*/

  double eps=1e-10, step=1, e0=DBL_MAX, chk=0, sum;
  int i, worked=0,failed=0,n21=N/2+1,nit=0;
  double *A=(double *) calloc(n21*dim,sizeof(double));
  double *d=(double *) calloc(n21,sizeof(double));
  double *work=(double *) calloc(n21,sizeof(double));
  DATA_TYPE * Awork=(DATA_TYPE *) calloc(n21*dim,sizeof(DATA_TYPE));
  double dt[MAX_DIM], ldeth,e2, lt[MAX_DIM],tmax;
  double grad[MAX_DIM],th[MAX_DIM];

  (void) ceps;	/* to avoid compiler warning */

  CST_ASSERT(d, "");
  CST_ASSERT(work, "");
  CST_ASSERT(Awork, "");

  if(A==0) oops("Cannot allocate A");


  for(tmax=0,i=0; i<dim; ++i) tmax=MAX(fabs(t[i]),tmax);

  make_a(indexes,dim, N,A);

  chk = testlam(lambda, A, n21, dim, d);

  if(chk) {
     for(i=0; i<dim; ++i) lambda[i] = 0;
     /* printf("Warning bad initial lambda\n"); */
     chk = testlam(lambda, A, n21, dim, d);
  }

  if(chk) {
     printf("Cannot initialize lambda\n");
  }

  while(nit < MAXITER && failed < MAXFAIL) {

    /*  [grad,d] = gradt(A,lam);
    */
    gradt(A, lambda, n21, dim, d, grad, work);
/*
printf("Grad:\n");
print_matrix(grad,dim,1);
*/

    /*
    [dt,ldeth] = hessn_solv(d,A,t-grad);
    */
/*
printf("T:\n");
print_matrix(t,dim,1);
*/
    for(i=0; i<dim; ++i) dt[i] = t[i] - grad[i];
    hessn_solv(d, A, n21, dim, dt, &ldeth, work, Awork);

    /*   lt = lam + step*dt;
    */
    for(i=0; i<dim; ++i) lt[i] = lambda[i]+dt[i]*step;
/*
printf("DT:\n");
print_matrix(dt,dim,1);
*/


    /* chk=testlam(lt,A);
    */
    chk = testlam(lt, A, n21, dim, d);

    while(chk) {
      #if(DEBUG)
      printf("GET_LAM: Bounce chk=%e, step=%e\n",chk,step);
      #endif
      step = step/2;
      for(i=0; i<dim; ++i) lt[i] = lambda[i]+dt[i]*step;
      chk = testlam(lt, A, n21, dim, d);
      worked=0;
    }

    /*
    [th,d]=gradt(A,lt);
    */
    gradt(A, lt, n21, dim, d, th, work);

    /*   e2 = sum((th-t).^2);
    */
    for(e2=0,i=0; i<dim; ++i) e2 += (th[i]-t[i])*(th[i]-t[i]);

    /* printf("E2=%e\n",e2); */

    if(e2/tmax  < eps) { break; }

    if(e2 < e0) {
      #if(DEBUG)
      printf("GET_LAM: Decreased(%e), step=%e.   #:^)   \n", e0-e2,step);
      #endif
      e0=e2;
      for(i=0; i<dim; ++i) lambda[i] = lt[i];
      step=MIN(1,step*1.9);
      worked=worked+1;
      failed=0;
    } else if(e2 > e0) {
      step=step/2;
      worked=0;
      #if(DEBUG)
      printf("GET_LAM: Increased(%e), step=%e.   #:^(   \n", e2/tmax,step);
      #endif
      failed++;
    } else  {
      step=MIN(1,step*1.9);
      failed++;
    }
      #if(DEBUG)
    printf("GET_LAM(%2d): e0=%10e, step=%10e\n", nit,e0,step);
      #endif
    nit++;
  }
  if(nit==MAXITER || failed==MAXFAIL) printf("Warning: No convergence in GET_LAM\n");

  /* c = [c0(d(1)); c1(d(2:n-1)); c0(d(n))];
     p =   -log(2*pi)*DIM/2 -ldeth/2 -sum(lam .* t) + sum(c);
  */
  sum  = c0(d[0]);
  for(i=1; i<n21-1; ++i) sum += c1(d[i]);
  sum += c0(d[n21-1]);
  for(i=0; i<dim; ++i) sum -= lambda[i]*t[i];
  *lp = -log(2*M_PI)*dim/2 - ldeth/2 + sum;
      #if(DEBUG)
  printf("GET_LAM(%2d): lp=%f\n",nit,*lp);
      #endif

  free(Awork);
  free(work);
  free(d);
  free(A);
}

/* version for arbitrary A

Note that A is the matrix you multiply the spectrum
with to get your feature vector.   N is the FFT size
*/
void get_lam3(double *t, int dim, int ceps ,int N, double *lambda,  double *lp, double *A){

  double eps=1e-10, step=1, e0=DBL_MAX, chk=0, sum;
  int i, worked=0,failed=0,n21=N/2+1,nit=0;
  double *d=(double *) calloc(n21,sizeof(double));
  double *work=(double *) calloc(n21,sizeof(double));
  DATA_TYPE * Awork=(DATA_TYPE *) calloc(n21*dim,sizeof(DATA_TYPE));
  double dt[MAX_DIM], ldeth,e2, lt[MAX_DIM],tmax;
  double grad[MAX_DIM],th[MAX_DIM];

  (void) ceps;	/* to avoid compiler warning */

  CST_ASSERT(d, "");
  CST_ASSERT(work, "");
  CST_ASSERT(Awork, "");

  for(tmax=0,i=0; i<dim; ++i) tmax=MAX(fabs(t[i]),tmax);

  chk = testlam(lambda, A, n21, dim, d);

  if(chk) {
     for(i=0; i<dim; ++i) lambda[i] = 0;
     /* printf("Warning bad initial lambda\n"); */
     chk = testlam(lambda, A, n21, dim, d);
  }

  if(chk) {
     printf("Cannot initialize lambda\n");
  }

  while(nit < MAXITER && failed < MAXFAIL) {

    /*  [grad,d] = gradt(A,lam);
    */
    gradt(A, lambda, n21, dim, d, grad, work);

    /*
    [dt,ldeth] = hessn_solv(d,A,t-grad);
    */
    for(i=0; i<dim; ++i) dt[i] = t[i] - grad[i];
    hessn_solv(d, A, n21, dim, dt, &ldeth, work, Awork);

    /*   lt = lam + step*dt;
    */
    for(i=0; i<dim; ++i) lt[i] = lambda[i]+dt[i]*step;

    /* chk=testlam(lt,A);
    */
    chk = testlam(lt, A, n21, dim, d);

    while(chk) {
      #if(DEBUG)
      printf("GET_LAM: Bounce chk=%e, step=%e\n",chk,step);
      #endif
      step = step/2;
      for(i=0; i<dim; ++i) lt[i] = lambda[i]+dt[i]*step;
      chk = testlam(lt, A, n21, dim, d);
      worked=0;
    }

    /*
    [th,d]=gradt(A,lt);
    */
    gradt(A, lt, n21, dim, d, th, work);

    for(e2=0,i=0; i<dim; ++i) e2 += (th[i]-t[i])*(th[i]-t[i]);

    if(e2/tmax  < eps) { break; }

    if(e2 < e0) {
      #if(DEBUG)
      printf("GET_LAM: Decreased(%e), step=%e.   #:^)   \n", e0-e2,step);
      #endif
      e0=e2;
      for(i=0; i<dim; ++i) lambda[i] = lt[i];
      step=MIN(1,step*1.9);
      worked=worked+1;
      failed=0;
    } else if(e2 > e0) {
      step=step/2;
      worked=0;
      #if(DEBUG)
      printf("GET_LAM: Increased(%e), step=%e.   #:^(   \n", e2/tmax,step);
      #endif
      failed++;
    } else  {
      step=MIN(1,step*1.9);
      failed++;
    }
      #if(DEBUG)
    printf("GET_LAM(%2d): e0=%10e, step=%10e\n", nit,e0,step);
      #endif
    nit++;
  }
  if(nit==MAXITER || failed==MAXFAIL) printf("Warning: No convergence in GET_LAM\n");

  sum  = c0(d[0]);
  for(i=1; i<n21-1; ++i) sum += c1(d[i]);
  sum += c0(d[n21-1]);
  for(i=0; i<dim; ++i) sum -= lambda[i]*t[i];
  *lp = -log(2*M_PI)*dim/2 - ldeth/2 + sum;

  free(Awork);
  free(work);
  free(d);
}



/* multiply MATLAB-style matrices.  C = A * B
*/
void
matlab_mul(double *c,	/* double c[bc*ar] */
    double *a, int ar, int ac,	/* double a[ac*ar] */
    double *b, int br, int bc)	/* double a[bc*br] */
{
    int i,j,k;
    double sum;
    if(ac != br) {
         printf("AC != BR !!! \n"), oops("dimension mismatch");
    }

    for(i=0; i<ar; ++i) {
        for(j=0; j<bc; ++j) {
            sum=0;
            for(k=0; k<ac; ++k) {
                sum += a[i+k*ar] * b[k+j*br];
            }
            c[i+j*ar] = sum;
        }
    }
}


/*
function w = psiz(z)
   z=z(:); M=length(z); N=100;
   n=[N:-1:1]';
   t1=1/(N+.5); t2=t1*t1;
   z1=z-1; c=1./(N+.5+z1).^2;
   t3=-.577215664901532861+sum(1./n);
   a=repmat(n,1,M)+repmat(z1',N,1);
   b=sum(1./a)';
   w=t3-b+log(1+t1*z1)...
   -1/24*(t2-c)+7/960*(t2*t2-c.*c);
return
*/


double psiz(double z_value) {

  int       loop;
  int       loop2;
  int       n_value=100;
  double    t1;
  double    t2;
  double    t3;
  double    float_counter;
  double    w_constant;
  double    w_value;
  double    b_value;
  double    c_value;
  double    n_plus_half;


  n_plus_half = ((double) n_value) + 0.5;
  t1 = 1.0 / n_plus_half;
  t2 = t1 * t1;
  float_counter = 1.0;
  t3 = -.57721566490153286;
  for (loop = n_value; loop != 0; loop--)
    {
      t3 += (1.0/float_counter);
      float_counter = float_counter + 1.0;
    }
  w_constant = t3 - (t2/24.0) + (7.0*t2*t2/960.0);

  z_value = z_value - 1.0;
  c_value = 1.0/(n_plus_half + z_value);
  c_value *= c_value;
  b_value = 0.0;
  float_counter = z_value + 1.0;
  for (loop2 = n_value; loop2 != 0; loop2--) {
          b_value += (1.0/float_counter);
          float_counter = float_counter + 1.0;
  }
  w_value = w_constant - b_value + log((1.0 + (t1 * z_value))) + 
     (c_value / 24.0) - ((7.0/960.0)*c_value*c_value);
  return(w_value);
}

/*
function w = psi1z(z)
  z=z(:); M=length(z); N=100;
  n=[N:-1:0]';
  c=1./(N+.5+z); d=c.*c;
  a=repmat(n,1,M)+repmat(z',N+1,1);
  b=sum(1./a.^2)';
  w=b+c.*(1-1/12*d.*(1-.35*d));
return
*/

double psi1z(double z_value) {

  int       loop2;
  int       n_value=100;
  double    float_counter;
  double    w_value;
  double    b_value;
  double    c_value;
  double    d_value;
  double    n_plus_half;

  n_plus_half = ((double) n_value) + 0.5;

  c_value = 1.0/(n_plus_half + z_value);
  d_value = c_value*c_value;
  b_value = 0.0;
  float_counter = z_value;
  for (loop2 = n_value + 1; loop2 != 0; loop2--) {
          b_value += (1.0/(float_counter*float_counter));
          float_counter = float_counter + 1.0;
  }
  w_value = b_value + (c_value * (1.0 - ((d_value/12.0)*(1.0 - (d_value * 0.35)))));
  return(w_value);
}
