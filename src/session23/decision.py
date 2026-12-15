"""Expected HarmonicDCG search and independent blind 596 -> 298 + 298 scoring.

A first-order inclusion test is a candidate generator, not a proof of global
optimality for a finite set or for an expectation of a ratio. The Monte Carlo
step samples actual labels and split assignments, using common random numbers.
"""
import numpy as np
from scipy.special import expit, logit
from functools import lru_cache
from scipy.stats import hypergeom

GAMMAS = (0.,.2,.4,.628,.8,1.,1.5)
BAND = (.538,.558)

def harmonic(q,r):
    return 2*q*r/np.maximum(q+r,1e-12)

@lru_cache(None)
def weights(n,target):
    # Conditional on an item being sampled, the # earlier items present
    # is hypergeometric. This evaluates the exact expected DCG numerator.
    if n<=target: return 1/np.log2(2+np.arange(n))
    j = np.arange(target)
    return hypergeom.pmf(j[None,:],n-1,np.arange(n)[:,None],target-1)@(1/np.log2(j+2))

def shift(p,venues,reference,alpha):
    if not 0<=alpha<=.30: raise ValueError('alpha outside permitted range')
    z = p.copy()
    if alpha==0: return z
    for v,prior in reference.items():
        m = venues==v
        if m.any():
            diff = logit(np.clip(prior,.01,.99))-logit(np.clip(p[m].mean(),.01,.99))
            z[m] = expit(logit(np.clip(p[m],1e-7,1-1e-7))+alpha*np.clip(diff,-1,1))
    return z

def fixed(p,mu,allowed,target):
    w = weights(len(p),target)
    total = max(p.sum(),1e-8)
    gamma,Q = .628,.55
    seen = set()
    traces = []
    for _ in range(32):
        score = mu+gamma*p
        ix = allowed[score[allowed]>Q-1.e-10]
        if not len(ix): break
        sig = ix.tobytes()
        if sig in seen: break
        seen.add(sig)
        m = len(ix)
        Q = w[:m]@np.sort(mu[ix])[::-1]/w[:m].sum()
        R = p[ix].sum()/total
        traces.append((float(gamma),m,float(Q),float(R)))
        gamma = Q*Q*w[:m].sum()/max(total*R*R*w[min(m,len(p)-1)],1e-8)
    return traces

def candidates(p,mu,allowed,target,band):
    trace = fixed(p,mu,allowed,target)
    weights0 = weights(len(p),target)
    lo,hi = (1,len(allowed)) if band is None else (
        min(len(allowed),max(1,int(np.ceil(len(p)*band[0])))),
        min(len(allowed),int(np.floor(len(p)*band[1]))))
    seen = set()
    for gamma in [*GAMMAS,*[s[0] for s in trace]]:
        order = allowed[np.argsort(-(mu[allowed]+gamma*p[allowed]),kind='stable')]
        for size in range(lo,hi+1):
            keep = np.zeros(len(p),bool)
            keep[order[:size]] = True
            key = keep.tobytes()
            if key in seen: continue
            seen.add(key)
            q = np.sort(mu[keep])[::-1]@weights0[:size]/weights0[:size].sum()
            r = p[keep].sum()/max(p.sum(),1.e-8)
            yield keep,gamma,float(harmonic(q,r))

def simulate_expected(masks,p,mu,target,draws,seed,probs=None):
    rng = np.random.default_rng(seed)
    order = np.argsort(-mu,kind='stable')
    n = len(order)
    masks = masks[:,order]
    discount = np.r_[0.,1/np.log2(2+np.arange(n))]
    if probs is None:
        # Adjacent-point distribution preserving both supplied moments.
        gain = np.clip(mu/np.maximum(p,1.e-8)*4,1,4)
        probs = np.c_[1-p,p[:,None]*np.maximum(0,1-np.abs(gain[:,None]-np.arange(1,5)))]
    cdf = probs[order].cumsum(1)[:,:4]
    total = np.zeros(len(masks))
    for i in range(0,draws,128):
        batch = min(draws-i,128)
        u = rng.random((batch,n))
        gain = (u[:,:,None]>cdf).sum(2)*.25
        split = np.argsort(rng.random((batch,n)),axis=1)[:,:target]
        split.sort(axis=1)
        y = np.take_along_axis(gain,split,1)
        pos = y>0
        den = pos.sum(1).clip(min=1)
        for j in range(0,len(masks),32):
            active = masks[j:j+32,split]
            w = discount[active.cumsum(2)]*active
            q = (w*y).sum(2)/w.sum(2).clip(min=1.e-8)
            r = (active*pos).sum(2)/den
            total[j:j+32] += harmonic(q,r).sum(1)
    return total/draws

def exact_expected_harmonic_dcg_select(p_worth,mu_gain,force_zero,target_n=298,*,
        band=None,gate=None,draws=512,seed=42,probs=None,detail=False):
    p,mu = map(lambda a:np.array(a,dtype=float,copy=True),(p_worth,mu_gain))
    zero = np.asarray(force_zero,bool)
    if not (p.ndim==1 and p.shape==mu.shape==zero.shape and np.isfinite(p+mu).all()
            and ((0<=p)&(p<=1)&(mu>=0)&(mu<=p+1e-6)).all()):
        raise ValueError('Invalid probability or gain')
    p[zero] = mu[zero] = 0.
    a = p.copy() if gate is None else np.where(zero,0.,gate)
    allowed = np.where((~zero)&(mu>0))[0]
    if not len(allowed): return (mu,{}) if detail else mu
    target = min(target_n,len(p))
    rows = list(candidates(a,mu,allowed,target,band))
    if not rows: raise ValueError('Empty feasible interval')
    plug = np.array([r[2] for r in rows])
    if draws:
        if probs is not None:
            probs = probs.copy()
            probs[zero] = [1.,0.,0.,0.,0.]
        values = simulate_expected(np.stack([r[0] for r in rows]),p,mu,target,draws,seed,probs)
    else:
        values = plug
    best = int(values.argmax())
    sel,gamma,_ = rows[best]
    result = np.where(sel,mu,0.)
    if not detail: return result
    audit = dict(kept=int(sel.sum()),gamma=gamma,expected=float(values[best]),draws=draws,
        fixed_path=fixed(a,mu,allowed,target),unique_subsets=len(rows),
        scores=[[float(g),int(mask.sum()),float(v),float(h)] for (mask,g,h),v in zip(rows,values)])
    return result,audit

def prefix(p,mu,z,kappa=1.,gamma=0.,band=None):
    ix = np.flatnonzero(~z)
    ix = ix[np.argsort(-(mu[ix]+gamma*p[ix]))]
    w = weights(len(p),298)[:len(ix)]
    q = np.cumsum(mu[ix]*w)/np.cumsum(w)
    r = np.cumsum(p[ix])/max(p[ix].sum(),1e-9)
    values = harmonic(q**kappa,r)
    if band is not None:
        counts = np.arange(1,len(values)+1)
        values[(counts<len(p)*band[0])|(counts>len(p)*band[1])] = -np.inf
    size = 1+np.argmax(values)
    out = np.zeros_like(p)
    out[ix[:size]] = mu[ix[:size]]
    return out

@lru_cache(None)
def samples(n,trials):
    rng = np.random.default_rng(42)
    return np.stack([rng.choice(n,596,replace=False) for _ in range(trials)])

def evaluate(y,p,g,zero,mode='policy',trials=1000,probs=None,venues=None,prior=None,alpha=0.,draws=0):
    ix = samples(len(y),trials)
    b = p[ix]
    mu = b*g[ix]
    blocked = zero[ix]
    if mode=='policy':
        # Common 55% policy for standalone model comparisons.
        order = np.argsort(-np.where(blocked,-1.,mu+.628*b),axis=1)
        kept = np.argsort(order,axis=1)<328
        priority = np.where(kept&~blocked,mu,0.)
    else:
        priority = np.zeros_like(mu)
        for i,indices in enumerate(ix):
            if mode in ['mu_prefix','kappa','mu_band','kappa_band']:
                priority[i] = prefix(b[i],mu[i],blocked[i],1.06 if mode.startswith('kappa') else 1.,
                                     band=BAND if mode.endswith('_band') else None)
            else:
                gate = shift(b[i],venues[indices],prior,alpha) if alpha else None
                priority[i] = exact_expected_harmonic_dcg_select(b[i],mu[i],blocked[i],
                    band=BAND if mode=='band' else None,gate=gate,draws=draws,seed=42+i,
                    probs=probs[indices] if probs is not None else None)
    pr = priority.reshape(-1,298)
    truth = y[ix].reshape(-1,298)
    order = np.argsort(-pr,axis=1,kind='stable')
    rated = np.take_along_axis(truth,order,axis=1)
    kept = np.take_along_axis(pr,order,axis=1)>0
    w = kept/np.log2(2+np.arange(298))
    Q = (w*(rated-1)/4).sum(1)/w.sum(1).clip(min=1e-9)
    R = (kept&(rated>1)).sum(1)/(rated>1).sum(1).clip(min=1)
    scores = harmonic(Q,R)
    return dict(mean=float(scores.mean()),p10=float(np.percentile(scores,10)),Q=float(Q.mean()),R=float(R.mean()),
                kept=float(kept.mean()),trials=trials,sd=float(scores.std()))

