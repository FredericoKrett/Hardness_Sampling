"""Rerun of ID and TU, SVC, L0 = max(5,c). Same protocol, splits and seeds as experiments/active_learning_experiment.py.
fix: (1 - margin) * density [/ sim to L]; old: margin * density (as in the repo, for validation).
Density sums are updated incrementally instead of recomputed at each query (same values up to rounding)."""
import os; os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,glob,time,warnings; import numpy as np,pandas as pd
from sklearn.svm import SVC; from sklearn.metrics import cohen_kappa_score,pairwise_distances; from sklearn.model_selection import StratifiedKFold
from multiprocessing import Pool
warnings.filterwarnings('ignore')
HERE=os.path.dirname(os.path.abspath(__file__)); D=os.path.join(HERE,'..','..','datasets','csv',''); OUT=os.path.join(HERE,'saida','')
os.makedirs(OUT,exist_ok=True)
sim=lambda A,B:1/(1+pairwise_distances(A,B))
def init(X,y,tr,fold):
    Xt,yt=X[tr],y[tr]; rng=np.random.default_rng(seed=42+fold); l=[rng.choice(np.where(yt==c)[0]) for c in np.unique(yt)]
    if (m:=5-len(l))>0: l.extend(rng.choice(np.setdiff1d(np.arange(yt.size),l),size=m,replace=False))
    return Xt,yt,np.array(l)
def run(a):
    ds,old=a; f=OUT+ds+('_old' if old else '_fix')+'.csv'
    if os.path.exists(f): return ds,0
    t0=time.time(); d=pd.read_csv(D+ds+'.csv'); X=d.iloc[:,:-1].to_numpy(); y=d.iloc[:,-1].to_numpy(); rows=[]
    for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y)):
        Xt,yt,l=init(X,y,tr,fold); u0=np.delete(np.arange(len(yt)),l)
        S0=np.concatenate([sim(Xt[u0[i:i+1000]],Xt[u0]).sum(1) for i in range(0,len(u0),1000)]); L0=sim(Xt[u0],Xt[l]).sum(1)
        for B in (1,10,25):
            for meth in ('density_weighted_sampling','training_utility_sampling'):
                np.random.seed(fold); lab=list(l); u=u0.copy(); S=S0.copy(); SL=L0.copy()
                c=SVC(probability=True).fit(Xt[lab],yt[lab]); rows.append((ds,meth,B,fold,0,cohen_kappa_score(y[te],c.predict(X[te]))))
                for q in range(1,100//B+1):
                    if len(u)==0: break
                    if len(u)>B:
                        p=c.predict_proba(Xt[u]); pp=-np.partition(-p,1,axis=1); mg=pp[:,0]-pp[:,1]
                        v=(mg if old else 1-mg)*S/len(u)
                        if meth[0]=='t': v=v/(SL/len(lab))
                        k=np.argpartition(-v,B-1)[:B]
                    else: k=np.arange(len(u))
                    new=u[k]; keep=np.ones(len(u),bool); keep[k]=False; u=u[keep]; 
                    s=sim(Xt[u],Xt[new]).sum(1) if len(u) else 0; S=S[keep]-s; SL=SL[keep]+s; lab+=list(new)
                    c=SVC(probability=True).fit(Xt[lab],yt[lab]); rows.append((ds,meth,B,fold,q,cohen_kappa_score(y[te],c.predict(X[te]))))
    pd.DataFrame(rows,columns='dataset method B fold query kappa'.split()).to_csv(f,index=False); return ds,time.time()-t0
if __name__=='__main__':
    old=sys.argv[1]=='old'; ds=sorted((os.path.basename(f)[:-4] for f in glob.glob(D+'*.csv')),key=lambda x:os.path.getsize(D+x+'.csv')); 
    if old: ds=ds[:45:3]
    t=time.time()
    with Pool(2) as p:
        for i,(n,s) in enumerate(p.imap_unordered(run,[(x,old) for x in ds])): print(i+1,n,round(s),round(time.time()-t),flush=True)
