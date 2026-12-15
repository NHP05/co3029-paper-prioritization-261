import json
import numpy as np
from scipy.special import softmax,expit
from src.session23.meta import conditional,moments
from src.session23.data import splits
from src.session24.inputs import SOURCES,ROOT as PREV,LEGEND,p7
from src.session24.bench import simple
from src.session24.fusion import partitions
from src.session24.decision import value
from scipy.stats import spearmanr
from .hedge import ROOT

MODELS=ROOT/'models'

def decode(logits):
    # Fixed after the seed-42 sensitivity check, shared across seeds and folds.
    h=logits.astype(float)
    c=softmax(h[:,2:]/1.5,axis=1)
    p=.5*(expit(h[:,0]/1.5)+1-c[:,0])
    g=.5*(.25+.75*expit(h[:,1])+conditional(c))
    return np.c_[p,g,moments(c,p,g)]

def foldset(z,n,prefix,seed,balanced=True):
    files=[MODELS/f'{n}_{prefix}{j}_{seed}.npz' for j in range(5)]
    if not all(f.exists() for f in files): return None
    old=list(splits())
    out=np.zeros((len(z['y_ge'])+596,7))
    seen=np.zeros(len(z['y_ge']),int)
    pairs=list(partitions(z))
    with np.load('artifacts/session23_ld1/splits_10fold_v23.npz') as index:
        for j,f in enumerate(files):
            with np.load(f) as data:
                v=data['va']
                if prefix=='pair':
                    tr=np.intersect1d(old[2*j][1],old[2*j+1][1])
                    va=np.union1d(old[2*j][2],old[2*j+1][2])
                else:
                    _,tr,va=old[10+j]
                assert np.array_equal(data['tr'],tr) and np.array_equal(v,va)
                assert np.array_equal(data['ids'],np.r_[index['train_ids'][v],z['test_ids']])
                ix=np.searchsorted(z['ids_ge'],index['train_ids'][v])
                if prefix=='pair': assert np.array_equal(ix,pairs[j][1])
                seen[ix]+=1
                x=decode(data['logits']) if balanced else data['pred']
                out[ix]=x[:len(v)]
                out[-596:]+=x[len(v):]/5
    assert (seen==1).all() and np.allclose(out[:,2:].sum(1),1.,atol=1.e-6)
    return out

def encoder_summary(z):
    admitted={}
    author={}
    ledger={}
    for name in ['specter','scibert','bge']:
        entries=[json.loads(str(np.load(f)['info'])) for f in sorted(MODELS.glob(f'{name}_*.npz'))]
        if not entries: continue
        pilot=next(row for row in entries if row['key']=='pair0' and row['seed']==42)
        info=dict(pilot=pilot['auc'],wall=sum(row['seconds'] for row in entries),
                  peak=max(row['peak_gib'] for row in entries),jobs=entries,admitted=False)
        versions={}
        for seed in [42,1042,2042]:
            pred=foldset(z,name,'pair',seed)
            if pred is not None: versions[seed]=pred
        info['seeds']={str(seed):simple(a[:-596],z) for seed,a in versions.items()}
        if versions:
            raw=[foldset(z,name,'pair',s,False) for s in versions]
            info['raw_seeds']={str(s):simple(p[:-596],z) for s,p in zip(versions,raw)}
            info['raw']=simple(np.mean(raw,0)[:-596],z)
            x=np.mean(list(versions.values()),axis=0)
            info['full']=simple(x[:-596],z)
            info['admitted']=bool(name=='specter' or (info['full']['auc']>=.795 and info['pilot']>=.790 and info['full']['cond']>=.540 and info['full']['cal_ll']<=1.22))
            if info['admitted']: admitted[name]=x
            a=foldset(z,name,'l2t',42)
            if a is not None:
                info['raw_author']=simple(foldset(z,name,'l2t',42,False)[:-596],z)
                info['author']=simple(a[:-596],z)
                if info['admitted']: author[name]=a[:-596]
            np.savez_compressed(MODELS/f'full_{name}.npz',ids_ge=z['ids_ge'],test_ids=z['test_ids'],
                oof=x[:-596],test=x[-596:],**({} if a is None else {'author':a[:-596]}))
        info['decision']='admitted' if info['admitted'] else ('below pilot threshold' if pilot['auc']<.790
                          else 'below full threshold' if versions else 'not completed')
        ledger[name]=info
    return admitted,author,ledger


def pool(*rows):
    return p7(softmax(np.mean([np.log(x[:,2:].clip(1e-7)) for x in rows],0),axis=1))

def load():
    allowed=['ids_ge','test_ids','force_zero_ge','force_zero_test','venue_ge','venue_test',
             'y_ge','years','group','dual','unified','author_dual','author_unified','mixed_dual',*LEGEND[:-1]]
    with np.load(SOURCES) as f:
        z={k:f[k] for k in allowed}
    with np.load('artifacts/session23_ld1/oof_and_test_predictions_s23.npz') as f:
        for k in ['dual','unified','mixed_dual']:
            assert np.array_equal(z[k],np.vstack([f['clean_'+k if k!='mixed_dual' else k],f['test_'+k]]))
    z['clean']=pool(z['dual'],z['unified'])
    with np.load(ROOT/'hedge.npz') as h:
        z['hedge']=h['clean']
        z['reference']=h['reference']
        assert all('residual' not in k for k in h['clean_names'])
    return z

def prepare(z):
    ft,author,models=encoder_summary(z)
    assert len(models['specter']['seeds'])==3 and set(author)==set(ft)
    assert len(models)==3
    with np.load(PREV/'models/full_specter.npz') as f:
        assert np.array_equal(f['ids_ge'],z['ids_ge']) and np.array_equal(f['test_ids'],z['test_ids'])
        z['focal']=np.vstack([f['oof'],f['test']])
        af=f['author']
    with np.load(PREV/'paired/paired_oof.npz') as p:
        assert np.array_equal(p['ids'],z['ids_ge'])
        pb=pool(p['dual'],p['unified'])
    ab=pool(z['author_dual'],z['author_unified'])
    z['new']=pool(ft['specter'],ft['specter'],*ft.values()) if len(ft)>1 else ft['specter']
    z['specter_only']=ft['specter']
    au=pool(*author.values()) if len(ft)>1 else author['specter']
    z['combo']=.75*z['new']+.25*z['focal']
    diag={}
    sensitivity={'specter_only':models['specter']['full'],'seed_weighted':simple(z['new'][:-596],z),
                 'equal_backbones':simple(pool(*ft.values())[:-596],z)}
    for split,base,fresh,focal in [('paired',pb,z['new'][:-596],z['focal'][:-596]),('author',ab,au,af)]:
        diag[split]={}
        for k,x in [('base',base),('new',fresh),('focal',focal),('combo',.75*fresh+.25*focal),
                    ('base_new',pool(base,fresh)),('base_combo',pool(base,.75*fresh+.25*focal))]:
            diag[split][k]=simple(x,z)
            z[split+'_'+k]=x
    use=value(diag['paired']['combo'])>value(diag['paired']['new'])
    correlations={k:float(spearmanr(z['new'][:-596,i],z['focal'][:-596,i]).statistic)
                  for i,k in enumerate(['p','g'])}
    # Strict projections remove all historical sources without matched OOF.
    # Do not import weights fitted on mixed validation labels.
    for split in diag:
        x=z[split+('_combo' if use else '_new')]
        base=z[split+'_base']
        z[split+'_C_specter']=pool(base,ft['specter'][:-596] if split=='paired' else author['specter'])
        diag[split]['C_specter']=simple(z[split+'_C_specter'],z)
        for key,w in [('AB_C',.5),('C12',.15/.27),('C12_low',.10/.22),('C12_high',.20/.32),
                      ('D',.15/(.15+.15+.20)),('D12',.15/(.15+.12+.20))]:
            z[split+'_'+key]=p7(softmax(w*np.log(x[:,2:].clip(1e-6))+
                                  (1-w)*np.log(base[:,2:].clip(1e-6)),axis=1))
            diag[split][key]=simple(z[split+'_'+key],z)
    z['science']=z['combo'] if use else z['new']
    # Matched ablation keeps any admitted second encoder and S24's prior science model.
    z['control']=pool(*[v for k,v in ft.items() if k!='specter']) if len(ft)>1 else z['focal']
    if use: z['control']=.75*z['control']+.25*z['focal']
    return dict(models=models,strict=diag,include_focal=bool(use),focal_correlations=correlations,
                sensitivity=sensitivity)
