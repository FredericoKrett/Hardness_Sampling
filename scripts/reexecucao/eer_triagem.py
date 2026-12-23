import os; from id_tu import *; from eer_lib import eer
def go(ds,B,fold,tag):
    f=OUT+f'eer_{ds}_{B}_{fold}_{tag}.csv'
    if os.path.exists(f): return
    d=pd.read_csv(D+ds+'.csv');X=d.iloc[:,:-1].to_numpy(float);y=np.unique(d.iloc[:,-1],return_inverse=True)[1]
    tr,te=list(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y))[fold]; Xt,yt,l=init(X,y,tr,fold); u=np.delete(np.arange(len(yt)),l); l=list(l); rows=[]; t=time.time()
    for q in range(100//B+1):
        if q: 
            cl,yy=np.unique(yt[l],return_inverse=True); o,s,_=eer(Xt,np.array(l),u,yy,len(cl),B,0.02,512,1000*fold+q); l+=list(u[o]); u=np.delete(u,o)
        c=SVC().fit(Xt[l],yt[l]); rows.append((ds,'expected_error_reduction',B,fold,q,cohen_kappa_score(y[te],c.predict(X[te]))))
        if q in(1,5,10,50): print(ds,B,fold,tag,q,round(time.time()-t),flush=True)
    pd.DataFrame(rows,columns='dataset method B fold query kappa'.split()).to_csv(f,index=False)
T='turkiye-student optdigits texture nursery artificial-characters pendigits'.split(); done10=dict(zip(T,[1,2,2,1,1,1]))
J=[(d,25,f,'val') for d in ('texture','optdigits','turkiye-student','nursery') for f in range(3)]
J+=[(d,25,f,'new') for d in ('artificial-characters','pendigits') for f in range(5)]
J+=[(d,10,f,'val') for d in ('texture','optdigits') for f in range(2)]
J+=[(d,10,f,'new') for d in ('texture','optdigits','turkiye-student','artificial-characters','nursery','pendigits') for f in range(done10[d],5)]
J+=[('pendigits',1,4,'new'),('artificial-characters',1,4,'new')]
for j in J: go(*j)
print('ALL DONE')
