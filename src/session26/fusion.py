"""Low-dimensional nested calibration on frozen OOF predictions."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits
from src.session24.fusion import partitions,year
from src.session25.fusion import blend,select_grid,split
from .data import load,ROOT,p7,scores
import json

def grid(f):
    if f=='D': return np.array([[.5,.5]])
    if f=='B': return np.array([[a,20-a] for a in range(7,14)])/20
    return np.array([[a,b,20-a-b] for a in range(6,15) for b in range(5,20-a)])/20

def versions(f):
    fixed={'A':[[.35,.35,.30],[.4,.35,.25],[.5,.3,.2]],
           'C':[[.35,.35,.30],[.4,.35,.25],[.5,.3,.2]],
           'B':[[.5,.5],[.4,.6],[.6,.4]],'D':[[.5,.5]]}
    if f!='D': yield 'nested',grid(f)
    for j,w in enumerate(fixed[f]): yield 'fixed'+str(j),np.array([w])

def fit(z,x,t,q,y,W,inner):
    def choose(i):
        return W[0] if len(W)==1 else select_grid(x[t[i]],y[i],W)
    oof=np.zeros((len(t),5))
    for a,b in inner: oof[b]=blend(x[t[b]],choose(a))
    w=choose(np.arange(len(t)))
    val=blend(x[q],w)
    log=np.log(oof.clip(1e-10))
    def loss(temp):
        return -np.log(softmax(log/temp,axis=1)[np.arange(len(y)),y-1]).mean()
    temp=minimize_scalar(loss,bounds=(.55,1.65),method='bounded').x
    c=softmax(np.log(val.clip(1e-10))/temp,axis=1)
    venue=np.r_[z['venue_ge'],z['venue_test']]
    out=year(c,y,t,q,venue,z['years'],softmax(log/temp,axis=1))
    diff=float(abs(c-out)[venue[q]!='lpnmr'].max())
    assert diff==0
    return out,dict(w=w.tolist(),T=temp,non_lpnmr_max_abs_diff=diff)

def run(z):
    pred={}
    audit={}
    y=z['y_ge']
    n=len(y)
    for f,other in {'A':['orig','s21'],'B':['orig'],'C':['clean','s21h'],'D':['drop']}.items():
        for head in (['dual'] if f=='D' else ['unified','dual']):
            x=np.stack([z[k][:,2:] for k in [head]+other],axis=1)
            for mode,W in versions(f):
                name='_'.join([f,head,mode])
                a=np.zeros((n+596,5))
                folds=[]
                for j,(t,v) in enumerate(partitions(z)):
                    q=np.r_[v,np.arange(n,n+596)]
                    def nested(target):
                        return fit(z,x,t,q,target[t],W,split(t,target[t],z['group'],42+j))
                    out,r=nested(y)
                    changed=y.copy()
                    changed[v]=1+changed[v]%5
                    check,_=nested(changed)
                    r['delta_oof']=float(abs(out-check).max())
                    assert r['delta_oof']==0
                    a[v]=out[:len(v)]
                    a[n:]+=out[len(v):]/5
                    folds.append(r)
                pred[name]=p7(a)
                audit[name]=dict(inputs=[head]+other,folds=folds,w=np.mean([r['w'] for r in folds],0).tolist())
        print(f,flush=True)
    return pred,audit
if __name__=='__main__':
    with threadpool_limits(1): pred,audit=run(load())
    np.savez_compressed(ROOT/'fusion.npz',**pred)
    (ROOT/'folds.json').write_text(json.dumps(audit,indent=2))
