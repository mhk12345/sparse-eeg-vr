import numpy as np, warnings
import sklearn.decomposition._fastica as F
from sklearn.exceptions import ConvergenceWarning
B=2048
def par(X,tol,g,fun_args,max_iter,w_init):
    """sklearn's _ica_par (logcosh, alpha=1) computed block by block; same arithmetic, less memory traffic"""
    assert fun_args.get("alpha",1.0)==1.0
    W=F._sym_decorrelation(w_init); p=X.shape[1]; k=W.shape[0]
    XB=[np.ascontiguousarray(X[:,i:i+B]) for i in range(0,p,B)]; XT=[b.T for b in XB]
    for ii in range(max_iter):
        A=np.zeros((k,X.shape[0]));s=np.zeros(k)
        for b,bt in zip(XB,XT):
            u=W@b; np.tanh(u,u); A+=u@bt; s+=b.shape[1]-np.einsum("ij,ij->i",u,u)
        W1=F._sym_decorrelation(A/p-(s/p)[:,None]*W)
        lim=max(abs(abs(np.einsum("ij,ij->i",W1,W))-1)); W=W1
        if lim<tol: break
    else: warnings.warn("FastICA did not converge",ConvergenceWarning)
    return W,ii+1
