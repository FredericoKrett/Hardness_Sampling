// Expected error reduction (log loss) for an RBF C-SVC with Platt scaling and pairwise coupling, following libsvm.
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>
#include <cstring>
#include <omp.h>
using namespace std; typedef vector<double> vd; typedef vector<float> vf;
// C=1, eps=1e-3, second-order working set selection, no shrinking; K is n x n, y=+-1; returns coef=alpha*y and rho
static void smo(const double*K,const int*y,int n,double*coef,double&rho){
  double a[512],G[512]; for(int i=0;i<n;i++){a[i]=0;G[i]=-1;}
  for(int it=0;it<100000;it++){ double Gm=-1e300,GM=-1e300,best=1e300;int i=-1,j=-1;
    for(int t=0;t<n;t++) if(y[t]>0?a[t]<1:a[t]>0){double v=-y[t]*G[t]; if(v>=Gm){Gm=v;i=t;}}
    if(i<0)break; const double*Ki=K+i*n;
    for(int t=0;t<n;t++) if(y[t]>0?a[t]>0:a[t]<1){double v=y[t]*G[t]; if(v>=GM)GM=v; double g=Gm+v; if(g>0){double q=2-2*Ki[t]; if(q<=0)q=1e-12; double o=-g*g/q; if(o<=best){best=o;j=t;}}}
    if(Gm+GM<1e-3||j<0)break; const double*Kj=K+j*n; double q=2-2*Ki[j]; if(q<=0)q=1e-12; double oi=a[i],oj=a[j];
    if(y[i]!=y[j]){double d=(-G[i]-G[j])/q,df=a[i]-a[j];a[i]+=d;a[j]+=d; if(df>0){if(a[j]<0){a[j]=0;a[i]=df;}}else if(a[i]<0){a[i]=0;a[j]=-df;} if(df>0){if(a[i]>1){a[i]=1;a[j]=1-df;}}else if(a[j]>1){a[j]=1;a[i]=1+df;}}
    else{double d=(G[i]-G[j])/q,s=a[i]+a[j];a[i]-=d;a[j]+=d; if(s>1){if(a[i]>1){a[i]=1;a[j]=s-1;}}else if(a[j]<0){a[j]=0;a[i]=s;} if(s>1){if(a[j]>1){a[j]=1;a[i]=s-1;}}else if(a[i]<0){a[i]=0;a[j]=s;}}
    double di=(a[i]-oi)*y[i],dj=(a[j]-oj)*y[j]; for(int t=0;t<n;t++)G[t]+=y[t]*(di*Ki[t]+dj*Kj[t]);}
  double ub=1e300,lb=-1e300,sf=0;int nf=0; for(int t=0;t<n;t++){double g=y[t]*G[t]; if(a[t]>=1){if(y[t]<0)ub=min(ub,g);else lb=max(lb,g);}else if(a[t]<=0){if(y[t]>0)ub=min(ub,g);else lb=max(lb,g);}else{nf++;sf+=g;}}
  rho=nf?sf/nf:(ub+lb)/2; for(int t=0;t<n;t++)coef[t]=a[t]*y[t];}
static void sigmoid_train(int l,const double*dec,const int*lab,double&A,double&B){
  double p1=0,p0=0;for(int i=0;i<l;i++)if(lab[i]>0)p1++;else p0++; double hi=(p1+1)/(p1+2),lo=1/(p0+2);double t[512];
  A=0;B=log((p0+1)/(p1+1));double f=0; auto obj=[&](double A,double B){double f=0;for(int i=0;i<l;i++){double z=dec[i]*A+B; f+= z>=0? t[i]*z+log1p(exp(-z)) : (t[i]-1)*z+log1p(exp(z));}return f;};
  for(int i=0;i<l;i++)t[i]=lab[i]>0?hi:lo; f=obj(A,B);
  for(int it=0;it<100;it++){double h11=1e-12,h22=1e-12,h21=0,g1=0,g2=0; for(int i=0;i<l;i++){double z=dec[i]*A+B,p,q; if(z>=0){p=exp(-z)/(1+exp(-z));q=1/(1+exp(-z));}else{p=1/(1+exp(z));q=exp(z)/(1+exp(z));} double d2=p*q;h11+=dec[i]*dec[i]*d2;h22+=d2;h21+=dec[i]*d2;double d1=t[i]-p;g1+=dec[i]*d1;g2+=d1;}
    if(fabs(g1)<1e-5&&fabs(g2)<1e-5)break; double det=h11*h22-h21*h21,dA=-(h22*g1-h21*g2)/det,dB=-(-h21*g1+h11*g2)/det,gd=g1*dA+g2*dB,s=1; bool ok=false;
    while(s>=1e-10){double nA=A+s*dA,nB=B+s*dB,nf=obj(nA,nB); if(nf<f+1e-4*s*gd){A=nA;B=nB;f=nf;ok=true;break;} s/=2;} if(!ok)break;}}
struct Pair{vector<int> id; vd coef; double rho,A,B;};
template<class KF> static void fitpair(const vector<int>&I,const vector<int>&J,KF kf,mt19937&g,Pair&P){
  int ni=I.size(),n=ni+J.size(); P.id=I;P.id.insert(P.id.end(),J.begin(),J.end()); static thread_local vd K,S; K.resize(n*n);S.resize(n*n); int y[512];
  for(int a=0;a<n;a++){y[a]=a<ni?1:-1;K[a*n+a]=1;for(int b=0;b<a;b++)K[a*n+b]=K[b*n+a]=kf(P.id[a],P.id[b]);}
  P.coef.resize(n); int pm[512];double dec[512];iota(pm,pm+n,0);for(int i=0;i<n;i++)swap(pm[i],pm[i+g()%(n-i)]);
  for(int f=0;f<5;f++){int b=f*n/5,e=(f+1)*n/5,m=0,tr[512],yy[512],np=0;for(int i=0;i<n;i++)if(i<b||i>=e){tr[m]=pm[i];yy[m]=y[pm[i]];np+=yy[m]>0;m++;}
    if(np==0||np==m){double v=m==0?0:(np?1:-1);for(int i=b;i<e;i++)dec[pm[i]]=v;continue;}
    for(int a=0;a<m;a++)for(int c=0;c<m;c++)S[a*m+c]=K[tr[a]*n+tr[c]]; double co[512],rho;smo(S.data(),yy,m,co,rho);
    for(int i=b;i<e;i++){double s=-rho;for(int a=0;a<m;a++)s+=co[a]*K[pm[i]*n+tr[a]];dec[pm[i]]=s;}}
  sigmoid_train(n,dec,y,P.A,P.B); smo(K.data(),y,n,P.coef.data(),P.rho);}
#define W 16
// r[pair]: n probabilities of the first class; writes the entropy of each point (and p if asked)
static void couple(int k,const vector<const float*>&R,int n,float*H,float*Pout){
  vector<float> Qb(k*k*W); float*Q=Qb.data(); const float eps=0.005f/k;
  for(int s=0;s<n;s+=W){int w=min(W,n-s); alignas(64) float p[64][W],Qp[64][W],pQp[W],act[W];
    if(k==2){for(int l=0;l<W;l++){float v=l<w?R[0][s+l]:.5f;p[0][l]=v;p[1][l]=1-v;}}
    else{ memset(Q,0,sizeof(float)*k*k*W); int c=0;
      for(int i=0;i<k;i++)for(int j=i+1;j<k;j++,c++){const float*r=R[c]+s;float*Qij=Q+(i*k+j)*W,*Qji=Q+(j*k+i)*W,*Qi=Q+(i*k+i)*W,*Qj=Q+(j*k+j)*W; for(int l=0;l<w;l++){float a=r[l],b=1-a;Qij[l]=Qji[l]=-a*b;Qi[l]+=b*b;Qj[l]+=a*a;}}
      for(int i=0;i<k;i++)for(int l=w;l<W;l++)Q[(i*k+i)*W+l]=1;
      for(int i=0;i<k;i++)for(int l=0;l<W;l++)p[i][l]=1.f/k;
      for(int it=0;it<100;it++){ for(int l=0;l<W;l++)pQp[l]=0; for(int t=0;t<k;t++){float*q=Qp[t];for(int l=0;l<W;l++)q[l]=0;for(int j=0;j<k;j++){const float*Qt=Q+(t*k+j)*W;for(int l=0;l<W;l++)q[l]+=Qt[l]*p[j][l];}for(int l=0;l<W;l++)pQp[l]+=p[t][l]*q[l];}
        float me[W]={0};for(int t=0;t<k;t++)for(int l=0;l<W;l++)me[l]=max(me[l],fabsf(Qp[t][l]-pQp[l])); float any=0;for(int l=0;l<W;l++){act[l]=(l<w&&me[l]>=eps)?1.f:0.f;any+=act[l];} if(any==0)break;
        for(int t=0;t<k;t++){const float*Qtt=Q+(t*k+t)*W;float d[W],iv[W];for(int l=0;l<W;l++){d[l]=act[l]*(pQp[l]-Qp[t][l])/Qtt[l];p[t][l]+=d[l];iv[l]=1/(1+d[l]);pQp[l]=(pQp[l]+d[l]*(d[l]*Qtt[l]+2*Qp[t][l]))*iv[l]*iv[l];}
          for(int j=0;j<k;j++){const float*Qt=Q+(t*k+j)*W;for(int l=0;l<W;l++){Qp[j][l]=(Qp[j][l]+d[l]*Qt[l])*iv[l];p[j][l]*=iv[l];}}}}}
    float h[W]={0},sm[W]={0};for(int t=0;t<k;t++)for(int l=0;l<W;l++){float v=max(p[t][l],1e-12f);h[l]-=v*logf(v);sm[l]+=v;} for(int l=0;l<w;l++)H[s+l]=h[l]/sm[l]+logf(sm[l]);
    if(Pout)for(int t=0;t<k;t++)for(int l=0;l<w;l++)Pout[(size_t)(s+l)*k+t]=p[t][l];}}
static void probcol(const Pair&P,const float*const*Kc,int n,float*r){for(int i=0;i<n;i++)r[i]=-P.rho;
  for(size_t a=0;a<P.id.size();a++)if(P.coef[a]!=0){float c=P.coef[a];const float*k=Kc[P.id[a]];for(int i=0;i<n;i++)r[i]+=c*k[i];}
  float A=P.A,B=P.B;for(int i=0;i<n;i++){float z=min(max(r[i]*A+B,-80.f),80.f);float v=1/(1+expf(z));r[i]=min(max(v,1e-7f),1-1e-7f);}}
extern "C" // X: n_l+n_u rows (labeled first), d cols; y: class index of labeled; returns number of exact evaluations
long eer(const float*X,int nl,int nu,int d,const int*y,int k,int B,double frac,int m,unsigned seed,int*out,double*score){
  int N=nl+nu; vector<vf> D2(nl,vf(N)); vd sx(N,0),sxx(N,0); 
  #pragma omp parallel for
  for(int i=0;i<N;i++){double a=0,b=0;for(int j=0;j<d;j++){double v=X[(size_t)i*d+j];a+=v;b+=v*v;}sx[i]=a;sxx[i]=b;}
  #pragma omp parallel for
  for(int l=0;l<nl;l++)for(int i=0;i<N;i++){float s=0;const float*a=X+(size_t)l*d,*b=X+(size_t)i*d;for(int j=0;j<d;j++){float t=a[j]-b[j];s+=t*t;}D2[l][i]=s;}
  double s1=0,s2=0;for(int l=0;l<nl;l++){s1+=sx[l];s2+=sxx[l];} auto gam=[&](double a,double b,int n){double M=(double)n*d,mu=a/M,v=b/M-mu*mu;return v>0?1/(d*v):1.0;};
  vector<vector<int>> cls(k);for(int l=0;l<nl;l++)cls[y[l]].push_back(l); int np=k*(k-1)/2; double gL=gam(s1,s2,nl);
  // model on L: class probabilities of the pool
  vf P((size_t)nu*k); vector<int> sub(nu);iota(sub.begin(),sub.end(),0);mt19937 g0(seed);for(int i=0;i<min(m,nu);i++)swap(sub[i],sub[i+g0()%(nu-i)]);m=min(m,nu);
  vector<vf> KL(nl,vf(nu)),KS(nl,vf(m)); for(int l=0;l<nl;l++){for(int i=0;i<nu;i++)KL[l][i]=expf(-(float)gL*D2[l][nl+i]);for(int i=0;i<m;i++)KS[l][i]=KL[l][sub[i]];}
  vector<vf> RS(np,vf(m)); {vector<const float*>kc(nl),rp;for(int l=0;l<nl;l++)kc[l]=KL[l].data();vector<vf>R(np,vf(nu));int c=0;for(int i=0;i<k;i++)for(int j=i+1;j<k;j++,c++){Pair q;fitpair(cls[i],cls[j],[&](int a,int b){return exp(-gL*D2[a][b]);},g0,q);probcol(q,kc.data(),nu,R[c].data());rp.push_back(R[c].data());for(int t=0;t<m;t++)RS[c][t]=R[c][sub[t]];}
    vf H(nu);couple(k,rp,nu,H.data(),P.data());}
  vd s0(nu,0); vector<int> ord(nu);iota(ord.begin(),ord.end(),0); int nc=nu;
  if(frac<1){
    #pragma omp parallel
    {vf kx(m),H(m);vector<vf>Rn(k,vf(m));vector<const float*>kc(nl+1),rp(np);for(int l=0;l<nl;l++)kc[l]=KS[l].data();kc[nl]=kx.data();
    #pragma omp for schedule(dynamic,16)
    for(int x=0;x<nu;x++){const float*xx=X+(size_t)(nl+x)*d;for(int t=0;t<m;t++){float s=0;const float*b=X+(size_t)(nl+sub[t])*d;for(int j=0;j<d;j++){float v=xx[j]-b[j];s+=v*v;}kx[t]=expf(-(float)gL*s);}
      for(int c=0;c<k;c++){mt19937 g(seed*31u+x*64u+c);auto C=cls[c];C.push_back(nl);int q=0;for(int i=0;i<k;i++)for(int j=i+1;j<k;j++,q++){if(i!=c&&j!=c){rp[q]=RS[q].data();continue;}
          Pair pr;auto kf=[&](int a,int b)->double{if(a==nl)swap(a,b);return b==nl?(double)KL[a][x]:exp(-gL*D2[a][b]);};fitpair(i==c?C:cls[i],j==c?C:cls[j],kf,g,pr);int o=i==c?j:i;probcol(pr,kc.data(),m,Rn[o].data());rp[q]=Rn[o].data();}
        couple(k,rp,m,H.data(),0);double h=0;for(int t=0;t<m;t++)h+=H[t];s0[x]+=P[(size_t)x*k+c]*h;}}}
    nc=min(nu,max((int)(frac*nu),max(60,6*B)));partial_sort(ord.begin(),ord.begin()+nc,ord.end(),[&](int a,int b){return s0[a]<s0[b];});}
  vd fin(nu,1e300);vd bestB(B,1e300);long ev=0;
  #pragma omp parallel reduction(+:ev)
  {vector<vf>K(nl+1,vf(nu)),R(np,vf(nu));vf H(nu);vector<const float*>kc(nl+1),rp(np);for(int l=0;l<=nl;l++)kc[l]=K[l].data();for(int q=0;q<np;q++)rp[q]=R[q].data();
  #pragma omp for schedule(dynamic,1)
  for(int z=0;z<nc;z++){int x=ord[z];mt19937 g(seed*7919u+x);const float*xx=X+(size_t)(nl+x)*d;double gm=gam(s1+sx[nl+x],s2+sxx[nl+x],nl+1);float gf=gm;
    for(int l=0;l<nl;l++){const float*D=D2[l].data()+nl;float*o=K[l].data();for(int i=0;i<nu;i++)o[i]=expf(-gf*D[i]);}
    for(int i=0;i<nu;i++){float s=0;const float*b=X+(size_t)(nl+i)*d;for(int j=0;j<d;j++){float v=xx[j]-b[j];s+=v*v;}K[nl][i]=expf(-gf*s);}
    vector<int> co(k);iota(co.begin(),co.end(),0);sort(co.begin(),co.end(),[&](int a,int b){return P[(size_t)x*k+a]>P[(size_t)x*k+b];});
    // pairs without the hypothesized class are the same for every label given gamma; only Platt permutations would differ
    vector<vf>*base=&R; vector<vf> Rb(np,vf(nu));int q=0;for(int i=0;i<k;i++)for(int j=i+1;j<k;j++,q++){Pair pr;fitpair(cls[i],cls[j],[&](int a,int b){return exp(-gm*D2[a][b]);},g,pr);probcol(pr,kc.data(),nu,Rb[q].data());}
    double tot=0;bool cut=false;for(int c:co){double pc=P[(size_t)x*k+c];auto C=cls[c];C.push_back(nl);q=0;for(int i=0;i<k;i++)for(int j=i+1;j<k;j++,q++){if(i!=c&&j!=c){rp[q]=Rb[q].data();continue;}
        Pair pr;auto kf=[&](int a,int b)->double{if(a==nl)swap(a,b);return exp(-gm*(b==nl?D2[a][nl+x]:D2[a][b]));};fitpair(i==c?C:cls[i],j==c?C:cls[j],kf,g,pr);probcol(pr,kc.data(),nu,R[q].data());rp[q]=R[q].data();}
      couple(k,rp,nu,H.data(),0);ev++;double h=0;for(int i=0;i<nu;i++)h+=H[i];h-=H[x];tot+=pc*h;double bb;
      #pragma omp atomic read
      bb=bestB[B-1];
      if(tot>bb){cut=true;break;}}
    if(!cut){
      #pragma omp critical
      {fin[x]=tot;if(tot<bestB[B-1]){bestB[B-1]=tot;for(int i=B-1;i>0&&bestB[i]<bestB[i-1];i--)swap(bestB[i],bestB[i-1]);}}}}}
  partial_sort(ord.begin(),ord.begin()+min(B,nu),ord.end(),[&](int a,int b){return fin[a]<fin[b];});for(int i=0;i<B;i++){out[i]=ord[i];score[i]=fin[ord[i]];} return ev;}
