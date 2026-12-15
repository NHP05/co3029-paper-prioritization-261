"""Source provenance and reconstruction of each original export."""
from pathlib import Path
import json
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.session23.pipeline import ARCH,digest,serialize
from src.session24.inputs import SOURCES,p7,scores
from src.session24.decision import VENUES
from src.session25.pipeline import ARCHIVES,PRED as S25
from src.optimization.caruana_ensemble import (_compute_vy_expected_worth_for_sample,
    apply_per_venue_prior_shift_logit_adjustment as adjust,solve_per_venue_shrunk_prior_alignment as solve)
from src.optimization.postprocess import OptimalPriorityPostProcessor
from .recover import ROOT
FILES={'S23':'session23_ld1_066842.csv','S16H':'session16_hedge_066810.csv',
       'S21P':'session21_primary_066732.csv','S25':'session25_ld3_066270.csv'}
HASH={**ARCHIVES,FILES['S25']:'6300bc1bc0a7a1c9a658aef3f6fcac2e1f4fa719272481e0c98531ca8576c140',
      FILES['S21P']:'47991280a125770406985b0eaea396127b8d4179afd7ea28a4d5c97032b58ab6'}
META=['ids_ge','test_ids','venue_ge','venue_test','force_zero_ge','force_zero_test','years','group','y_ge']
def archives(ids):
    for k,h in HASH.items():
        assert digest((ARCH/k).read_bytes())==h,k
    out={}
    for k,name in FILES.items():
        frame=pd.read_csv(ARCH/name)
        assert np.array_equal(ids,frame.id)
        out[k]=frame.priority.values
    return out

def load():
    with np.load(SOURCES) as f: z={k:f[k] for k in META}
    with np.load('artifacts/session23_ld1/oof_and_test_predictions_s23.npz') as f:
        for h in ['dual','unified']: z[h]=np.vstack([f['mixed_'+h],f['test_mixed_'+h]])
        for k in ('ids_ge','test_ids','y_ge'): assert np.array_equal(z[k],f[k])
    with np.load(S25.parent/'hedge.npz') as h: z.update(orig=h['reference'],clean=h['clean'])
    with np.load(S25) as f:
        z['drop']=f['drop_D_nested']
        for k in ('ids_ge','test_ids','y_ge'): assert np.array_equal(z[k],f[k])
    with np.load(ROOT/'s21.npz') as f:
        assert np.array_equal(z['ids_ge'],f['ids']) and np.array_equal(z['test_ids'],f['test'])
        for k in ('s21','s21h'):
            z[k]=p7(f[k])
            z[k+'_author']=p7(f[k+'_author'])
    for k in ('dual','unified','orig','clean','s21','s21h','drop'):
        x=z[k]
        assert x.shape==(2377,7) and np.isfinite(x).all() and np.allclose(x[:,2:].sum(1),1)
    z['overall'],z['targets']=_compute_vy_expected_worth_for_sample(z['venue_ge'],z['years'][:-596],
                           z['y_ge']>1,z['venue_test'],z['years'][-596:],VENUES)
    return z

def historical(z):
    ids=z['test_ids']
    v=z['venue_test']
    refs=archives(ids)
    src={'S23':'unified','S16H':'orig','S21P':'s21'}
    rows={}
    tr=pd.DataFrame(dict(id=z['ids_ge'],venue=z['venue_ge'],year=z['years'][:-596],Label=z['y_ge']))
    te=pd.DataFrame(dict(id=ids,venue=v,year=z['years'][-596:]))
    for label,k in src.items():
        x=z[k]
        c=x[-596:,2:]
        if label=='S23':
            p,g=x[-596:,:2].T
            mu=p*g
            ix=np.argsort(-np.where(z['force_zero_test'],-1,mu+.8*p))[:332]
            pr=np.zeros(596)
            pr[ix]=10*mu[ix]
            buf=serialize(ids,pr)
            aligned=c
        else:
            if label=='S16H':
                info=json.loads(Path('artifacts/session16_dm/ensemble_summary.json').read_bytes())
                delta=info['per_venue_alpha_ablation']['hedge']['selected_delta_by_venue']
            else:
                pa=solve(tr,te,x[:-596,2:],c,shrink_alphas=[.5],run_oof_ablation=False)
                delta=pa['selected_delta_by_venue']
            aligned=adjust(c,v,delta)
            pr=OptimalPriorityPostProcessor(target_eval_n=298,decoupled=False,q_weight_kappa=1.10 if label=='S16H' else 1.09,
                use_theorem2_selection=False).transform(aligned,force_zero_mask=z['force_zero_test'])
            if label=='S16H': pr=pr.round(6)
            buf=pd.DataFrame(dict(id=ids,priority=pr)).to_csv(index=False).encode()
        a=refs[label]
        rows[label]=dict(archive_sha=digest((ARCH/FILES[label]).read_bytes()),replay_sha=digest(buf),
            rho=float(spearmanr(a,pr).statistic),flips=int(((pr>0)!=(a>0)).sum()),error=float(abs(a-pr).max()),
            drift=100*max(abs((1-aligned[v==j,0]).mean()-z['targets'][j]) for j in VENUES))
        print(label,rows[label],flush=True)
        assert rows[label]['rho']>=.999 and rows[label]['flips']==0
    pairs={}
    for a,b in combinations(src,2):
        u,w=[z[src[k]][:,0]*z[src[k]][:,1] for k in (a,b)]
        pairs[a+'-'+b]=dict(oof=spearmanr(u[:-596],w[:-596]).statistic,test=spearmanr(u[-596:],w[-596:]).statistic,
            priority=spearmanr(refs[a],refs[b]).statistic,flips=int(((refs[a]>0)!=(refs[b]>0)).sum()))
    return rows,pairs

if __name__=='__main__': print(historical(load())[1])
