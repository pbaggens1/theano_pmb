#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <malloc.h>
#include <time.h>


#define DTYPE double

/* This program solves 
   A * x = b   for x, where A is symmetric PD
               A gets set to cholesky decomp C
               b gets over-written with x
               c is the intermediate  x solution t
                    c = C\b
*/
#define C_IDX(i,j) ((i)*n+(j))
void chol_lower(DTYPE *Ap, DTYPE *bp, DTYPE *cp, int n, int m, int *fail)  {
    int i,j,k;
    DTYPE x,r,ldet=0;

    /* Compute the Cholesky Decomposition -> Ap  */
    for(j=0; j<n; ++j) {
       x = Ap[C_IDX(j,j)];
       for(k=0; k<j; ++k)  x -= Ap[C_IDX(j,k)]*Ap[C_IDX(j,k)];
       if(x<0) {
          *fail=1;
          return;
       }
       ldet += log(x);
       x = sqrt(x);
       Ap[C_IDX(j,j)]=x;
       r=1.0/x;
       for(i= j+1; i < n; i++) {
          x= Ap[C_IDX(i,j)];
          for(k = 0; k < j; k++) x -=  Ap[C_IDX(i,k)]*Ap[C_IDX(j,k)];
          Ap[C_IDX(i,j)] = x * r;  
       }
    }
    /* zero the upper triangle */
    for(j=0; j<n; ++j) {
       for(i= 0; i < j; i++) {
          Ap[C_IDX(i,j)] = 0;
       }
    }

    /* solve for intermediate column vector solution (2.53) */
    bp[0]=bp[0]/Ap[0];
    cp[0]=bp[0];
    for (k=1; k<n; ++k) {
        for (j=0; j<k; ++j) bp[k] -= bp[j]*Ap[C_IDX(k,j)];
        bp[k] /= Ap[C_IDX(k,k)];
        cp[k]=bp[k];
    }
    /* solve for final column vector solution */
    for(k=n-1; k>=0; --k) {
        for(j=k+1; j<n; ++j) {
            bp[k] -= bp[j] * Ap[C_IDX(j,k)];
        }
        bp[k] /= Ap[C_IDX(k,k)];
    }
   return;
}


#define EPS 1e-6

void apply_nonlin4(DTYPE a, int k, DTYPE *h, DTYPE *dh) {
   DTYPE u;
   u=1-2*a;
   //u = T.maximum(u, eps)
   if (u < EPS) u=EPS; 
   //h = k.dimshuffle('x',0)/u
   *h = k/u;
   // dhda= 2*h/u
   *dh = 2*(*h)/u;
}

#define TOL 1e-11
//#define TOL 1e-20

/*  Computes the saddle point lam for z=W'*x and the exponential distribution with DOF k
*/
void sp_exp(DTYPE *z, DTYPE *W, DTYPE *w, DTYPE *xp, DTYPE *dy, DTYPE *lam, DTYPE *tlam, DTYPE *dcz, DTYPE *err, DTYPE *LA, DTYPE *Cll, DTYPE *c, DTYPE *dl, int n, int *k, int dim) {
    // z   = (input) (dim,)
    // W   = (input) (n,dim)
    // lam = (output) (dim,)
    // 
    // w    = (work array) (n,)
    // xp   = (work array) (n,)
    // dy   = (work array) (n,)
    // tlam = (work array) (dim,)
    // dcz  = (work array) (dim,)
    // dl   = (work array) (dim,)
    // err  = (work array) (dim,)
    // LA   = (work array) (n,dim)
    // Cll  = (work array) (dim,dim)
    // c    = (work array) (dim,)
    // k    = (n,)
    int iter,i,j,l,fail=0;
    DTYPE s,step=.5,emin,etot,wmax,z2;

    for(z2=j=0;j<dim; ++j) z2 += z[j]*z[j];

    for(j=0;j<dim; ++j) tlam[j]=lam[j] = 0;

    for(iter=0; iter<200; ++iter) {

       // w = T.dot(lam.reshape(oshp), W.T)
       wmax=-1e30;
       for(i=0;i<n; ++i) {
          for(s=j=0;j<dim; ++j) s += tlam[j] * W[i*dim+j]; 
          if (s > wmax)  wmax=s;
          w[i]=s;
       }
       if (wmax > .49999) {
         //printf("IT(%d) wmax=%f, step=%f\n",iter,wmax,step);
         step=step/2;
         for(j=0;j<dim; ++j) tlam[j] = lam[j] + dl[j]*step;
         continue;
       }

       // xp,dy,ddy=apply_nonlin2(w,lyr.nonlin[0],s2=s2)
       for(i=0;i<n; ++i) apply_nonlin4(w[i], k[i], &xp[i], &dy[i]);

       //dcz = T.dot(xp, W)
       for(j=0;j<dim; ++j) {
          for(s=i=0;i<n; ++i) s += xp[i] * W[i*dim+j]; 
          dcz[j]=s;
       }

       //er = z.reshape(oshp)-dcz.reshape(oshp)
       for(j=0;j<dim; ++j) err[j]=z[j]-dcz[j];

       for(etot=j=0;j<dim; ++j) etot += err[j]*err[j];
       if (iter==0) {
           emin=etot;
       }
       if (etot > emin) {
         printf("FAIL(%2d) etot=%f, wmax=%f, step=%f\n",iter,etot/z2, wmax,step);
         step=step/2;
         for(j=0;j<dim; ++j) tlam[j]=lam[j]+dl[j]*step;
         continue;
       } else {
          printf("SUCCESS(%2d) etot=%24.20f, wmax=%f, step=%f\n",iter,etot/z2, wmax,step);
          for(j=0;j<dim; ++j) lam[j] = tlam[j];
          emin=etot;
          step=step*1.2;
          if (step>1.41) step=1.41;
          if (etot/z2 < TOL) break;
       }
      
       //LA = W.dimshuffle('x',0,1) * dy.dimshuffle(0,1,'x')
       for(i=0;i<n; ++i) {
          for(j=0;j<dim; ++j) LA[i*dim+j]  = W[i*dim+j] * dy[i]; 
       }

       //Cll=T.dot(LA,W).reshape( (nb,dim,dim))
       for(j=0;j<dim; ++j) {
          for(l=0;l<dim; ++l) {
              for(s=i=0;i<n; ++i) s += LA[i*dim+j] *  W[i*dim+l]; 
              Cll[j+l*dim]=s;
          }
       }
       /* 
           chol_lower(A, b, c, n, dim);
          This program solves 
          A * x = b   for x, where A is symmetric PD
                A gets set to cholesky decomp C
                b gets over-written with x
                c is the intermediate  x solution t
               c = C\b
       */
       for(j=0;j<dim; ++j) dl[j]=err[j];
       chol_lower(Cll, dl, c, n, dim, &fail);
       for(j=0;j<dim; ++j) tlam[j] = lam[j] + dl[j]*step;
    }
}

    // z   = (dim,)
    // W   = (n,dim)
    // w   = (work array) (n,)
    // xp  = (work array) (n,)
    // dy  = (work array) (n,)
    // lam = (output array) (dim,)
    // tam = (output array) (dim,)
    // dcz = (work) (dim,)
    // er  = (output array) (dim,)
    // LA  = (work) (n,dim)
    // Cll = (output array) (dim,dim)
    // c   = (work) (dim,)
    // k   = (n,)
/*
void sp_exp(DTYPE *z, DTYPE *W, DTYPE *w, DTYPE *xp, DTYPE *dy, DTYPE *lam, DTYPE *tlam, DTYPE *dcz, DTYPE *er, DTYPE *LA, DTYPE *Cll, DTYPE *c, DTYPE *dl, int n, int *k, int dim) {
*/

int main( int argc, char * argv[]) {

 
#define N 6
#define M 2
  int n=N, m=M, i, j;
  DTYPE  s, w[N], xp[N], dy[N], tlam[M], lam[M], dcz[M], er[M], LA[N*M], Cll[M*M], c[M], z[M], dl[M];
  DTYPE x[N]={.2, .3, .1, .2, .0, .5};
  DTYPE W[M*N]={-.1, -.2, -.3, .5, -.1, .3, -.2, .1, .1, -.1, .3, 0};
  int k[N]={1,2,2,2,2,1};

  // z=W' * x
  for(j=0;j<m; ++j) {
      for(s=i=0;i<n; ++i) s += x[i] * W[i*m+j]; 
      z[j]=s;
      //printf("Z(%d)=%f\n",j,z[j]);
  }
  sp_exp(z, W, w, xp, dy, lam, tlam, dcz, er, LA, Cll, c, dl, n, k, m);
}


