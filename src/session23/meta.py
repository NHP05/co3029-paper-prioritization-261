"""Nested holdout stacking. Only inner OOF predictions enter fitting methods."""
import json
import time
import numpy as np
from scipy.special import expit,logit,ndtri,softmax
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from src.optimization.s20_clean10f_ensemble import fit_vector_temp_bias_calibration, apply_vector_temp_bias_calibration
from .data import OUT, TEST, splits, records
from .train import ROOT, FAMILIES
from .learners import pack

GAIN = np.arange(5)*.25
LIMIT = .35

def clip(x):
    return np.clip(x,1e-5,1-1e-5)

def conditional(c):
    return np.clip((c@GAIN)/np.maximum(1-c[...,0],1.e-9),.251,.999)

def moments(c,p,g):
    # Exponential tilting on the positive simplex preserves the binary marginal.
    log = np.log(c[...,1:].clip(min=1.e-6))
    lo,hi = np.full_like(p,-48.),np.full_like(p,48.)
    for _ in range(34):
        mid = (lo+hi)/2
        x = softmax(log+mid[:,None]*GAIN[1:],axis=1)
        low = x@GAIN[1:]<g
        lo,hi = np.where(low,mid,lo),np.where(low,hi,mid)
    return np.c_[1-p,p[:,None]*x]

def weights(x,stage):
    x = np.maximum(x,0.)
    a = x[~stage].sum()
    if a<1.e-12: x[~stage] = 1.
    x /= x.sum()
    if x[stage].sum()>LIMIT:
        x[stage] *= LIMIT/x[stage].sum()
        x[~stage] *= (1-LIMIT)/x[~stage].sum()
    assert x[stage].sum()<=LIMIT+1.e-8
    return x

def screen(X,y,s):
    loss = -np.mean(np.where(y[:,None],np.log(clip(X)),np.log(clip(1-X))),0)
    corr = np.nan_to_num(np.corrcoef(X.T))
    keep = []
    for i in np.lexsort((loss,s)):
        if keep and np.abs(corr[i,keep]).max()>.985: continue
        keep.append(i)
    return np.array(keep)

def greedy(z,y,s):
    b = y.astype(bool)
    w = np.zeros(z.shape[1])
    for j in range(24):
        trial = (w+np.eye(len(w)))/(j+1)
        trial = trial[trial[:,s].sum(1)<=LIMIT+1.e-9]
        logit0 = z@trial.T
        bce = (np.logaddexp(0.,logit0)-b[:,None]*logit0).mean(0)
        ranks = rankdata(logit0,axis=0)
        auc = (ranks[b].sum(0)-b.sum()*(b.sum()+1)/2)/(b.sum()*(~b).sum())
        w = trial[(bce-.35*auc).argmin()]*(j+1)
    return weights(w,s)

def logistic(x,y,s,C):
    model = LogisticRegression(C=C,max_iter=300).fit(x,y)
    return weights(model.coef_[0],s)

def binary_candidates(X,y,T,v,vt,s):
    x,z = logit(clip(X)),logit(clip(T))
    w = greedy(x,y,s)
    wl = logistic(x,y,s,.055)
    base = .5*(w+wl)
    ranks = np.stack([np.searchsorted(np.sort(a),b) for a,b in zip(x.T,z.T)],1)
    probit = ndtri((ranks+.5)/(len(y)+1))
    out = [z@w,z@wl,1.55*(probit@weights(np.ones(len(w)),s))+logit(y.mean())]
    for C in [.015,.10,.5]:
        venue = z@base
        for k in np.unique(vt):
            mask = v==k
            if mask.sum()<35 or len(np.unique(y[mask]))<2: continue
            local = logistic(x[mask],y[mask],s,C)
            alpha = mask.sum()/(mask.sum()+250)
            venue[vt==k] = z[vt==k]@((1-alpha)*base+alpha*local)
        out.append(venue)
    return np.column_stack(out),base

def calibrate(z,b,q,method):
    if method=='iso':
        fit = IsotonicRegression(y_min=.01,y_max=.99,out_of_bounds='clip').fit(z,b)
        return fit.predict(q)
    def transform(x):
        if method=='beta': return np.c_[-np.logaddexp(0.,-x),np.logaddexp(0.,x)]
        return x[:,None]
    m = LogisticRegression(C=1.).fit(transform(z),b)
    return m.predict_proba(transform(q))[:,1]

def rank_candidates(X,y,T,s):
    y = (y-1)/4
    result = []
    for reg in [.1,1.,10.]:
        model = Ridge(alpha=reg,positive=True,tol=1.e-6).fit(X,y)
        w = weights(model.coef_,s)
        u,t = X@w,T@w
        slope = np.clip(np.cov(u,y)[0,1]/(u.var()+.0002),.5,2.)
        result.append(y.mean()+slope*(t-u.mean()))
    return np.column_stack(result)

def year_offset(p,b,v,yrs,vt,yt,raw):
    out = p.copy()
    for year in np.unique(yt[vt=='lpnmr']):
        a = (v=='lpnmr')&(yrs==year)
        m = (vt=='lpnmr')&(yt==year)
        if a.sum()<3: continue
        delta = (b[a].sum()-raw[a].sum())/(3.+np.sum(raw[a]*(1-raw[a])))
        out[m] = expit(logit(clip(p[m]))+delta)
    assert np.array_equal(out[vt!='lpnmr'],p[vt!='lpnmr'])
    return out

def fit_meta(A,B,y,v,vt,years,yt,part,stage):
    b = y>1
    keep = screen(A[:,:,0],b,stage)
    A,B,s = A[:,keep],B[:,keep],stage[keep]
    X,T = A[:,:,0],B[:,:,0]
    G,H = [np.column_stack([u[:,:,1],conditional(u[:,:,2:])]) for u in (A,B)]
    oof = np.zeros((len(y),6))
    gain = np.zeros((len(y),3))
    for i in range(5):
        valid = part==i
        a = ~valid
        oof[valid] = binary_candidates(X[a],b[a],X[valid],v[a],v[valid],s)[0]
        gain[valid] = rank_candidates(G[a&b],y[a&b],G[valid],np.tile(s,2))
    query,w = binary_candidates(X,b,T,v,vt,s)
    losses = (np.logaddexp(0,oof)-oof*b[:,None]).mean(0)
    chosen = 3+losses[3:].argmin()
    keys = [0,1,2,chosen]
    mix = softmax(-losses[keys]*55)
    z,q = oof[:,keys]@mix, query[:,keys]@mix
    methods = ['platt','beta','iso']
    calibrated = np.zeros((len(y),3))
    for i in range(5):
        m = part==i
        for j,method in enumerate(methods):
            calibrated[m,j] = calibrate(z[~m],b[~m],z[m],method)
    scores = np.array([log_loss(b,u) for u in calibrated.T])
    cal_w = softmax(-scores*125)
    pred = np.stack([calibrate(z,b,q,k) for k in methods],axis=1)@cal_w
    p = year_offset(pred,b,v,years,vt,yt,calibrated@cal_w)
    target = (y[b]-1)/4
    mse = ((gain[b]-target[:,None])**2).mean(0)
    rho = np.array([np.corrcoef(rankdata(target),rankdata(h))[0,1] for h in gain[b].T])
    gw = softmax(500*(.035*rho-mse))
    g = np.clip(rank_candidates(G[b],y[b],H,np.tile(s,2))@gw,.26,.99)
    # Unified counterfactual, including the same vector calibration.
    def pool(probs):
        return softmax(np.einsum('nmh,m->nh',np.log(probs[:,:,2:].clip(min=1e-6)),w),axis=1)
    vec = fit_vector_temp_bias_calibration(pool(A),y)
    c = apply_vector_temp_bias_calibration(pool(B),*vec)
    unified = pack(1-c[:,0],conditional(c),c)
    dual = pack(p,g,moments(c,p,g))
    meta = dict(retained=keep.tolist(),stage2_share=float(w[s].sum()),weights=w.tolist(),
        venue_C=[.015,.1,.5][chosen-3],binary_mix=mix.tolist(),calibration=cal_w.tolist(),cal_ll=scores.tolist(),
        gain_mix=gw.tolist(),non_lpnmr_max_abs_diff=float(np.abs(pred-p)[vt!='lpnmr'].max()))
    return dual,unified,meta

def single_cal(A,B,y):
    # Train both calibrators exclusively on each model's inner OOF rows.
    p = calibrate(logit(clip(A[:,0])),y>1,logit(clip(B[:,0])),'platt')
    pos = y>1
    m = Ridge(.18).fit(A[pos,1:2],(y[pos]-1)/4)
    g = m.predict(B[:,1:2]).clip(.26,.99)
    c = apply_vector_temp_bias_calibration(B[:,2:],*fit_vector_temp_bias_calibration(A[:,2:],y))
    return pack(p,g,moments(c,p,g))

def load_fold(name,tr,va,families):
    inner,outer,wall = {},{},{}
    for f in families:
        for stage in ((1,) if f=='contrast' else (1,2)):
            key = f+'_'+str(stage)
            with np.load(ROOT/f'{name}_{key}.npz') as m:
                assert np.array_equal(tr,m['tr']) and np.array_equal(va,m['va'])
                inner[key],outer[key],wall[key] = m['inner'],m['pred'],float(m['seconds'])
    return inner,outer,wall

def stack(d,fold,families):
    name,tr,va = fold
    inner,outer,wall = load_fold(name,tr,va,families)
    y = d.Label.fillna(0).to_numpy(int)
    v = d.venue.to_numpy(str)
    yr = d.year.values
    q = np.r_[va,TEST]
    a = d.id.values[tr]>=713
    t = tr[a]
    part = np.load(OUT/f'dm_v23_{name}.npz')['part'][t]
    stage = np.array([k.endswith('_2') for k in inner])
    A = np.stack(list(inner.values()),axis=1)[a]
    B = np.stack(list(outer.values()),axis=1)
    def predict(labels):
        return fit_meta(A,B,labels[t],v[t],v[q],yr[t],yr[q],part,stage)
    dual,unified,meta = predict(y)
    altered = y.copy()
    altered[va] = 1+altered[va]%5
    check = predict(altered)
    delta = max(np.abs(x-z).max() for x,z in zip([dual,unified],check[:2]))
    assert delta==0.
    meta['delta_oof'] = float(delta)
    outputs = {k:single_cal(inner[k][a],outer[k],y[t]) for k in inner}
    outputs.update(dual=dual,unified=unified)
    return outputs,meta,wall

def combine(d,families=FAMILIES):
    ge = np.flatnonzero((d.id>=713)&d.Label.notna())
    index = np.zeros(len(d),int)
    index[ge] = np.arange(len(ge))
    results,tests,audit,seconds = {},{},{},{}
    for fold in splits():
        name,tr,va = fold
        part = 'clean' if name.startswith('f10') else 'author'
        out,audit[name],wall = stack(d,fold,families)
        for key,pred in out.items():
            seconds[key] = seconds.get(key,0.)+wall.get(key,0.)
            results.setdefault(part+'_'+key,np.zeros((len(ge),7)))[index[va]] = pred[:len(va)]
            if part=='clean': tests.setdefault(key,[]).append(pred[len(va):])
        print(name,round(audit[name]['stage2_share'],3),flush=True)
    for k,v in tests.items():
        m = np.mean(v,0)
        # Average probabilities and expected gain coherently.
        c = m[:,2:]
        results['test_'+k] = pack(1-c[:,0],conditional(c),c)
    for x in results.values():
        assert np.isfinite(x).all() and np.allclose(x[:,2:].sum(1),1.)
    return results,audit,seconds

