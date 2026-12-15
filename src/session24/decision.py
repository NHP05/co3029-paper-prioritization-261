"""Reproducible 596 -> 298 + 298 paired evaluation with selection-only adjustment."""
import itertools
import numpy as np
from scipy.special import expit,logit
from src.session23.decision import samples,harmonic
from src.session23.pipeline import check
from .inputs import scores

VENUES=['cav','kr','lics','lpnmr']
GAMMAS=(0.,.35,.628,.80)
PENALTIES=(0.,.1,.2)
ALPHAS=(0.,.15,.25)
COUNTS=range(325,333)
MINIMUM=dict(auc=.8284034962493496,cond=.59974,cal_ll=1.13661,mean=.6281913)

def beats(m):
    return all((m[k]<v if k=='cal_ll' else m[k]>v) for k,v in MINIMUM.items())

def value(m):
    return m['mean']+.50*m['p10']+.45*m['auc']+.35*m['cond']-.55*m['cal_ll']

def offset(p,venue,priors):
    # Prior rates for each CV row are supplied by that row's meta-training partition.
    x=np.zeros_like(p)
    for j,v in enumerate(VENUES):
        m=venue==v
        avg=(p*m).sum(-1,keepdims=True)/m.sum(-1,keepdims=True).clip(min=1)
        x+=m*np.clip(logit(priors[...,j])-logit(avg.clip(.01,.99)),-1,1)
    return x

def select(probs,sigma,venue,zero,priors,gamma,penalty,alpha,k):
    p,g=probs[:,:2].T
    mu=p*g
    gate=expit(logit(p.clip(1.e-8,1-1.e-8))+alpha*offset(p,venue,priors))
    utility=mu+gamma*(gate-penalty*sigma)
    ix=np.argsort(-np.where(zero,-np.inf,utility),kind='stable')[:k]
    priority=np.zeros_like(p)
    priority[ix]=10*mu[ix]
    return priority,utility

def prepared(oof,y,zero,sigma,venue,priors,trials):
    ids=samples(len(y),trials)
    p,g=oof[:,:2].T
    # Sort each hidden half by unshifted mu once. Pruning never changes this order.
    half=ids.reshape(-1,298)
    order=np.argsort(-(p*g)[half],axis=1,kind='stable')
    ids=np.take_along_axis(half,order,axis=1).reshape(-1,596)
    d=offset(p[ids],venue[ids],priors[ids])
    return p[ids],(p*g)[ids],zero[ids],sigma[ids],y[ids].reshape(-1,298),d

def metrics(keep,y):
    k=keep.reshape(-1,298)
    disc=np.r_[0.,1./np.log2(2+np.arange(298))]
    w=disc[k.cumsum(1,dtype=np.int16)]*k
    q=(w*((y-1)*.25)).sum(1)/w.sum(1).clip(min=1.e-8)
    r=(k&(y>1)).sum(1)/(y>1).sum(1).clip(min=1)
    h=harmonic(q,r)
    return dict(mean=h.mean(),p10=np.percentile(h,10),q=q.mean(),recall=r.mean(),std=h.std())

def sweep(oof,test,z,sigma,prior,prior_test,trials=1000,full=True):
    y=z['y_ge']
    common=scores(oof,y)
    p,mu,zero,sig,truth,delta=prepared(oof,y,z['force_zero_ge'],sigma,z['venue_ge'],prior,trials)
    output=[]
    reuse={}
    v,z0,ids,st=z['venue_test'],z['force_zero_test'],z['test_ids'],z['sigma_test']
    base=logit(p.clip(1.e-8,1-1.e-8))
    for gamma,penalty,alpha in (itertools.product(GAMMAS,PENALTIES,ALPHAS) if full else [(.628,0.,0.)]):
        key=(gamma,penalty,alpha) if gamma else (0.,0.,0.)
        new=key not in reuse
        if new:
            u=np.where(zero,-np.inf,mu+gamma*(expit(base+alpha*delta)-penalty*sig))
            ranks=np.argsort(np.argsort(-u,axis=1,kind='stable'),axis=1)
            reuse[key]={}
        for k in (COUNTS if full else [328]):
            if new: reuse[key][k]=metrics(ranks<k,truth)
            row=dict(**common,**reuse[key][k],gamma=gamma,penalty=penalty,alpha=alpha,k=k)
            row['score']=value(row)
            row['improved']=beats(row)
            if test is not None:
                pr,_=select(test,st,v,z0,prior_test,gamma,penalty,alpha,k)
                audit=check(ids,pr,z0,v)
                row.update(guards=audit['passed'],ranks=list(audit['ranks'].values())[:7],
                           lpnmr=audit['by_venue']['lpnmr'])
            output.append(row)
    return output
