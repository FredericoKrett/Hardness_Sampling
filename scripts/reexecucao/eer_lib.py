import ctypes,os,numpy as np
L=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'eer.so')); L.eer.restype=ctypes.c_long
def eer(X,lab,u,y,k,B,frac,m,seed):
    A=np.ascontiguousarray(np.vstack([X[lab],X[u]]),np.float32); yy=np.ascontiguousarray(y,np.int32); o=np.zeros(B,np.int32); s=np.zeros(B); p=lambda a:a.ctypes.data_as(ctypes.c_void_p)
    ev=L.eer(p(A),len(lab),len(u),A.shape[1],p(yy),k,B,ctypes.c_double(frac),m,ctypes.c_uint(seed),p(o),p(s)); return o,s,ev
