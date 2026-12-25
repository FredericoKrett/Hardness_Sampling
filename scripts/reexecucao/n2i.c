// Gower distance and N2I scores for the pool. Same operations, in the same order, as gower_distance (hardness.py).
#include <math.h>
#include <float.h>
void build(double *restrict D,const double *restrict F,const double *restrict range,const int *restrict lab,long n,long m){ // F: feature-major
  for(long i=0;i<n;i++){ if(lab[i]<0) continue; double *restrict r=D+i*n; for(long j=i;j<n;j++) r[j]=0;
    for(long f=0;f<m;f++){ const double *restrict x=F+f*n; const double a=x[i],g=range[f],k=(double)m;
      for(long j=i;j<n;j++) r[j]+=fabs(a-x[j])/g/k; }
    for(long j=i+1;j<n;j++) D[j*n+i]=r[j]; r[i]=INFINITY; }
}
void score(const double *restrict D,const int *restrict lab,long n,double *restrict out){ // lab<0: no longer in the pool
  for(long i=0;i<n;i++){ if(lab[i]<0) continue; const double *restrict r=D+i*n; const int c=lab[i]; double a=INFINITY,b=INFINITY;
    #pragma omp simd reduction(min:a,b)
    for(long j=0;j<n;j++){ const double d=r[j]; const double p=lab[j]==c?d:INFINITY, q=(lab[j]!=c&&lab[j]>=0)?d:INFINITY; a=p<a?p:a; b=q<b?q:b; }
    out[i]=1-1/(a/(b>1e-15?b:1e-15)+1); }
}
