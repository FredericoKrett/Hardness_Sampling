"""Rerun of N2I, SVC, B = 1, 10 and 25. L0, BUDGET and SEED (random fallback) are environment variables; defaults: cold start. Same protocol, folds and seeds as experiments/active_learning_experiment.py.
Equivalent to intra_extra_ratio_sampling after the fix of the loop; the Gower matrix is recomputed only when the range of a feature
in the pool changes, instead of at every query. Usage: python n2i.py OUT_DIR DATASET [DATASET ...]. Finished datasets are skipped."""
import os; os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,time,ctypes,subprocess,warnings; import numpy as np,pandas as pd
from sklearn.svm import SVC; from sklearn.metrics import cohen_kappa_score; from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings('ignore')
HERE=os.path.dirname(os.path.abspath(__file__)); D=os.environ.get('CSV_DIR',os.path.join(HERE,'..','..','datasets','csv'))
L0=int(os.environ.get('L0',5)); BUDGET=int(os.environ.get('BUDGET',100)); SEED=int(os.environ.get('SEED',0))
def lib():
    so=os.path.join(HERE,f'n2i_{os.uname().nodename}.so')
    if not os.path.exists(so):
        t=so+f'.{os.getpid()}'; subprocess.run(['gcc','-O3','-march=native','-fopenmp-simd','-shared','-fPIC',os.path.join(HERE,'n2i.c'),'-o',t,'-lm'],check=True); os.replace(t,so)
    L=ctypes.CDLL(so); A=lambda t:np.ctypeslib.ndpointer(t,flags='C'); f,i=A(np.float64),A(np.int32); l=ctypes.c_long
    L.build.argtypes=[f,f,f,i,l,l]; L.score.argtypes=[f,i,l,f]; L.build.restype=L.score.restype=None; return L
def init(X,y,tr,fold):
    Xt,yt=X[tr],y[tr]; rng=np.random.default_rng(seed=42+fold); l=[rng.choice(np.where(yt==c)[0]) for c in np.unique(yt)]
    if (m:=L0-len(l))>0: l.extend(rng.choice(np.setdiff1d(np.arange(yt.size),l),size=m,replace=False))
    return Xt,yt,np.array(l)
def run(ds,out,batches=(1,10,25),info=None):
    C=lib(); d=pd.read_csv(os.path.join(D,ds+'.csv')); X=d.iloc[:,:-1].to_numpy(dtype=float); y=d.iloc[:,-1].to_numpy(); rows=[]; st=dict(build=0,score=0,fallback=0,queries=0)
    for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y)):
        Xt,yt,l=init(X,y,tr,fold); u0=np.delete(np.arange(len(yt)),l); P=Xt[u0]; n,m=P.shape; F=np.ascontiguousarray(P.T); G=np.empty((n,n)); used=None; whole=False
        for B in batches:
            np.random.seed(fold+1000*SEED); lab=list(l); on=np.arange(n)                       # on: pool instances, in the order of the original code
            c=SVC().fit(Xt[lab],yt[lab]); rows.append((ds,B,fold,0,cohen_kappa_score(y[te],c.predict(X[te]))))
            for q in range(1,BUDGET//B+1):
                if len(on)==0: break
                st['queries']+=1
                if len(on)>B:
                    p=c.predict(P[on]); v,cod,cnt=np.unique(p,return_inverse=True,return_counts=True)
                    if len(v)<2 or cnt.min()<2: k=np.random.choice(range(len(on)),size=B,replace=False); st['fallback']+=1   # as in hardness_method
                    else:
                        L=np.full(n,-1,np.int32); L[on]=cod; R=np.maximum(np.ptp(P[on],axis=0),1e-8)
                        if used is None or not np.array_equal(R,used):          # rows of queried instances are not refreshed
                            C.build(G,F,R,L,n,m); used=R; whole=len(on)==n; st['build']+=1
                        s=np.empty(n); C.score(G,L,n,s); st['score']+=1; k=np.argpartition(-s[on],B-1)[:B]
                else: k=np.arange(len(on))
                lab+=list(u0[on[k]]); on=np.delete(on,k); c=SVC().fit(Xt[lab],yt[lab]); rows.append((ds,B,fold,q,cohen_kappa_score(y[te],c.predict(X[te]))))
            if not whole: used=None                                                  # the next B starts from the full pool
    if info is not None: info.update(st)
    r=pd.DataFrame(rows,columns='dataset B fold query kappa'.split())
    if out: t=os.path.join(out,f'{ds}.{os.getpid()}.tmp'); r.to_csv(t,index=False); os.replace(t,os.path.join(out,ds+'.csv'))
    return r
if __name__=='__main__':
    out=sys.argv[1]; os.makedirs(out,exist_ok=True)
    for ds in sys.argv[2:]:
        if os.path.exists(os.path.join(out,ds+'.csv')): continue
        t=time.time(); i={}; run(ds,out,info=i); print(ds,round(time.time()-t,1),i,flush=True)
