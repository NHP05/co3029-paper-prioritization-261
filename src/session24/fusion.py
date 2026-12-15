"""Mixed OOF late fusion. Nested fitting conditional on frozen predictions only."""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.model_selection import StratifiedGroupKFold
from scipy.special import logit,expit,softmax
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from src.session23.meta import conditional, moments, year_offset
from src.optimization.s20_clean10f_ensemble import fit_vector_temp_bias_calibration as calibrate
from src.optimization.s20_clean10f_ensemble import apply_vector_temp_bias_calibration as apply
from .inputs import LEGEND,TABULAR,ROOT,p7
from .decision import VENUES,metrics

DUAL='S24_GRAND_QUALITY_WEIGHTED_DUAL'
UNIFIED='S24_GRAND_HYBRID_UNIFIED_CARUANA_L2'
LATE='S24_ORTHOGONAL_CHAMPION_LATE_BLEND'
HALF='S24_50_50_DUAL_UNIFIED_ENSEMBLE'
COST={'dual':.35,'unified':.35,'mixed_dual':.07,'mixed_unified':.07,TABULAR[-1]:1.}
CAP=.20

def limit(w,cost):
    """Upper bound both direct TabICL stage 2 and embedded clean stage 2."""
    safe=cost==0
    assert safe.any()
    w=np.maximum(w,0.)
    if w.sum()<1.e-10: w=np.ones_like(w)
    w=w/w.sum()
    if w@cost>CAP:
        excess=1-CAP/(w@cost)
        target=np.where(safe,w+1.e-10,0)
        w=w*(1-excess)+excess*target/target.sum()
    assert w@cost<=CAP+1.e-10
    return w

def aucs(z,b):
    r=rankdata(z,axis=0)
    return (r[b].sum(0)-b.sum()*(b.sum()+1)/2)/(b.sum()*(~b).sum())

def greedy(z,y,cost,steps=24):
    """Binary Caruana or log-geometric multiclass Caruana with BCE and AUC."""
    b=y>1
    n,m=z.shape[:2]
    w=np.zeros(m)
    for i in range(steps):
        cand=(w+np.eye(m))/(i+1)
        cand=cand[cand@cost<=CAP+1.e-10]
        if z.ndim==2:
            h=z@cand.T
            loss=(np.logaddexp(0,h)-h*b[:,None]).mean(0)-.35*aucs(h,b)
        else:
            p=softmax(np.einsum('nmc,km->nkc',z,cand),axis=2)
            ll=-np.log(p[np.arange(n),:,y-1].clip(min=1.e-10)).mean(0)
            q=1-p[:,:,0]
            binary=-np.log(np.where(b[:,None],q,1-q).clip(min=1.e-10)).mean(0)
            loss=.55*ll+.3*binary-.15*aucs(q,b)
        w=cand[loss.argmin()]*(i+1)
    return w/steps

def logprob(x):
    z=np.log(x[...,2:].clip(min=1.e-6))
    return z-z.mean(-1,keepdims=True)

def raw(x,y,t,q,cost):
    a=x[t]
    b=x[q]
    z,h=logprob(a),logprob(b)
    w=greedy(z,y,cost)
    log_a=z.reshape(len(t),-1)
    log_b=h.reshape(len(q),-1)
    lr=LogisticRegression(C=.025,max_iter=350,tol=1.e-7).fit(log_a,y)
    coef=lr.coef_.reshape(5,len(w),5)
    norm=np.abs(coef).sum((0,2))
    u=limit(norm,cost)
    # Cap effective L1 contribution, preserving the intercept and total scale.
    coef=coef*(u*norm.sum()/norm.clip(min=1.e-12))[None,:,None]
    l2=np.einsum('nmc,kmc->nk',h,coef)+lr.intercept_
    unified=softmax(.5*(np.einsum('nmc,m->nc',h,w)+l2),axis=1)
    X,T=[logit(p[:,:,0].clip(.001,.999)) for p in (a,b)]
    positive=y>1
    wc=greedy(X,y,cost)
    reg=LogisticRegression(C=.08,max_iter=250).fit(X,positive)
    wl=limit(reg.coef_[0],cost)
    wb=(wc+wl)/2
    # Outcome order and gain both enter the conditional fit. Negative rows
    # never participate in the ranker or its scale estimate.
    gain=(y[positive]-1)/4
    G=a[positive,:,1]
    fit=Ridge(alpha=.42,positive=True,tol=1.e-7).fit(G,gain)
    wr=limit(fit.coef_,cost)
    centered=rankdata(gain)-(.5+.5*len(gain))
    rho=rankdata(G,axis=0)
    rho-=rho.mean(0)
    rho=(centered@rho)/np.maximum(1.e-9,np.linalg.norm(centered)*np.linalg.norm(rho,axis=0))
    mse=np.mean((G-gain[:,None])**2,axis=0)
    quality=limit(softmax(65*rho-250*mse),cost)
    wg=.65*wr+.35*quality
    extra=dict(caruana=w.tolist(),l2=u.tolist(),binary=wb.tolist(),gain=wg.tolist(),
               max_share=float(max(r@cost for r in (w,u,wb,wg))))
    return np.c_[T@wb,b[:,:,1]@wg,unified],extra

def year(c,y,t,q,venue,years,inner):
    p=1-c[:,0]
    corrected=year_offset(p,y>1,venue[t],years[t],venue[q],years[q],1-inner[:,0])
    m=venue[q]=='lpnmr'
    result=c.copy()
    result[m,1:]*=(corrected[m]/p[m])[:,None]
    result[m,0]=1-corrected[m]
    assert np.array_equal(result[~m],c[~m])
    return result

def heads(x,y,t,q,cost,inner,venue,years):
    inner_raw=np.zeros((len(t),7))
    shares=[]
    for i,j in inner:
        inner_raw[j],diag=raw(x,y[i],t[i],t[j],cost)
        shares.append(diag['max_share'])
    out,info=raw(x,y,t,q,cost)
    info['inner_max']=max(shares)
    temp=calibrate(inner_raw[:,2:],y)
    c=apply(out[:,2:],*temp)
    c_in=apply(inner_raw[:,2:],*temp)
    unif=year(c,y,t,q,venue,years,c_in)
    pos=y>1
    binary=LogisticRegression(C=.5).fit(inner_raw[:,:1],pos)
    gain=Ridge(.12).fit(inner_raw[pos,1:2],(y[pos]-1)/4)
    def decode(h,probs):
        p=binary.predict_proba(h[:,:1])[:,1]
        g=(.8*gain.predict(h[:,1:2])+.2*conditional(probs)).clip(.255,.995)
        return moments(probs,p,g)
    dual=year(decode(out,c),y,t,q,venue,years,decode(inner_raw,c_in))
    info.update(temp=temp[0],bias=temp[1].tolist(),inner_oof_temp=True,non_lpnmr_max_abs_diff=0.)
    return {DUAL:dual,UNIFIED:unif,HALF:softmax(.5*np.log(dual)+.5*np.log(unif),axis=1)},info

def late(x,y,t,q,cost,inner,venue,years):
    """3 or 4 weights. Fit on outer training rows using frozen out-of-fold inputs."""
    logits=logprob(x[t])
    has_ft=x.shape[1]==4
    candidates=[]
    for ft in ([.0,.1,.2,.3] if has_ft else [0.]):
        for clean in [0.,.05,.10,.15]:
            for mix in [.15,.30,.45,.60,.75]:
                anchor=1-mix-clean-ft
                if anchor<.10: continue
                w=np.array([mix,anchor,clean]+([ft] if has_ft else []))
                if w@cost<=CAP+1.e-10: candidates.append(w)
    W=np.stack(candidates)
    probs=softmax(np.einsum('nmc,km->nkc',logits,W),axis=2)
    pos=y>1
    nll=-np.log(probs[np.arange(len(t)),:,y-1].clip(min=1.e-8)).mean(0)
    auc=aucs(1-probs[:,:,0],pos)
    gt=rankdata(y[pos])
    r=rankdata(conditional(probs[pos]),axis=0)
    rho=np.corrcoef(np.c_[gt,r].T)[0,1:]
    score=.45*auc+.35*rho-.55*nll
    w=W[score.argmax()]
    # Re-select weights independently in each inner training set for
    # temperature fitting to avoid self-calibration on the selected mixture.
    oof=np.zeros((len(t),5))
    for i,j in inner:
        b=pos[i]
        ll=-np.log(probs[i,:,y[i]-1].clip(min=1.e-8)).mean(0)
        rank=rankdata(conditional(probs[i[b]]),axis=0)
        r0=np.corrcoef(np.c_[rankdata(y[i[b]]),rank].T)[0,1:]
        s=.45*aucs(1-probs[i,:,0],b)+.35*r0-.55*ll
        oof[j]=probs[j,s.argmax()]
    temp=calibrate(oof,y)
    test=softmax(np.einsum('nmc,m->nc',logprob(x[q]),w),axis=1)
    out=year(apply(test,*temp),y,t,q,venue,years,apply(oof,*temp))
    return {LATE:out},dict(weights=w.tolist(),max_share=float(w@cost),temp=temp[0],
        bias=temp[1].tolist(),inner_oof_temp=True,non_lpnmr_max_abs_diff=0.)

def partitions(z):
    ids=z['ids_ge']
    with np.load('artifacts/session23_ld1/splits_10fold_v23.npz') as s:
        for j in range(5):
            v=np.union1d(s[f'f10_va_{2*j}'],s[f'f10_va_{2*j+1}'])
            va=np.searchsorted(ids,s['train_ids'][v])
            tr=np.setdiff1d(np.arange(len(ids)),va)
            assert np.array_equal(ids[va],s['train_ids'][v])
            assert not np.intersect1d(z['group'][tr],z['group'][va]).size
            yield tr,va

def rates(venue,y):
    return np.array([(y[venue==k]>1).mean() for k in VENUES])

def run(z,ft):
    y=z['y_ge']
    n=len(y)
    venue=np.r_[z['venue_ge'],z['venue_test']]
    years=z['years']
    source={**z,**ft}
    if ft: source['full_llrd']=p7(np.mean([a[:,2:] for a in ft.values()],axis=0))
    inputs={'stage1':['dual','unified',*ft,*LEGEND[:-1]],'tab2':['dual','unified',*ft,*LEGEND],
            'anchors':['mixed_dual','s21_stage1','dual']+(['full_llrd'] if ft else [])}
    priors=np.zeros((n,4))
    results,report={},{}
    with threadpool_limits(1):
        for label,keys in inputs.items():
            x=np.stack([source[k] for k in keys],axis=1)
            cost=np.array([COST.get(k,0.) for k in keys])
            fn=late if label=='anchors' else heads
            audit=[]
            for fold,(t,v) in enumerate(partitions(z)):
                q=np.r_[v,np.arange(n,n+596)]
                priors[v]=rates(venue[t],y[t])
                def nested(target):
                    splitter=StratifiedGroupKFold(5,shuffle=True,random_state=42+fold)
                    inner=list(splitter.split(t,target[t],z['group'][t]))
                    return fn(x,target[t],t,q,cost,inner,venue,years)
                outputs,info=nested(y)
                perturbed=y.copy()
                perturbed[v]=1+perturbed[v]%5
                compare,_=nested(perturbed)
                delta=max(float(np.abs(outputs[k]-compare[k]).max()) for k in outputs)
                assert delta==0 and max(info['max_share'],info.get('inner_max',0))<=CAP+1.e-9
                audit.append(dict(**info,delta_oof=delta,fold=fold))
                for name,c in outputs.items():
                    key=name+'__'+label
                    out=results.setdefault(key,np.zeros((n+596,5)))
                    out[v]=c[:len(v)]
                    out[n:]+=c[len(v):]/5
            report[label]=dict(inputs=keys,cost=cost.tolist(),folds=audit)
            print('finished',label,flush=True)
    assert all(np.allclose(x.sum(1),1.) for x in results.values())
    return {k:p7(x) for k,x in results.items()},report,priors,rates(venue[:n],y)
