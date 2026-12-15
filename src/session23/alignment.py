"""Read-only legacy diagnostics and final row-wise pooling. Never used for fitting."""
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from .data import OUT,records,splits,entities

LEGACY = {
    'compact':(10,'ft_bge_large_v5_compact_swa'),
    'bge':(7,'ft_bge_large_v3'),
    'persona':(10,'ft_cross_encoder_persona_bge_v5'),
    'pair':(18,'ft_ce_pair_persona_bgem3_v11_v4_3seed'),
    'rag':(19,'ft_ce_rag_exemplar_bgem3_v12'),
}
FOLDER = OUT/'alignment'

def provenance(d):
    ix = np.flatnonzero(d.Label.notna()&(d.id>=713))
    y = d.Label.values[ix]>1
    results = {}
    for key,(session,model) in LEGACY.items():
        path = next(Path('artifacts').glob(f'session{session}*/models/{model}.npz'))
        record = json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
        a = np.load(path)
        p = 1-a['oof_probs_l1'][:,0]
        assert len(p)==len(y) and abs(roc_auc_score(y,p)-record['metrics_l1']['binary_auc'])<.001
        l2 = path.with_name(model+'_l2_true.npz')
        by_fold = {}
        for name,tr,va in splits():
            if name.startswith('l2t') and not l2.exists(): continue
            pred = p if name.startswith('f10') else 1-np.load(l2)['oof_probs_l2_true'][:,0]
            loc = np.searchsorted(ix,va)
            by_fold[name] = float(roc_auc_score(y[loc],pred[loc]))
        results[key] = dict(model=model,original_auc=roc_auc_score(y,p),native_author=l2.exists(),
             native_author_auc=roc_auc_score(y,1-np.load(l2)['oof_probs_l2_true'][:,0]) if l2.exists() else None,
             regrouped_auc_diagnostic_only=by_fold,clean10_train_membership_verified=False,
             included_in_clean_stacker=False,source=str(path))
    return results

def blend(fresh,old,weight,dual):
    """Globally fixed logits. No fitting, training rows or calibration state."""
    from scipy.special import expit,logit,softmax
    from .meta import GAIN,clip,conditional,moments
    from .learners import pack
    assert old.shape==(5,len(fresh),5) and 0<=weight<=1
    logits = np.log(old.clip(min=1.e-5)).mean(0)
    c = softmax((1-weight)*np.log(fresh[:,2:].clip(min=1.e-5))+weight*logits,axis=1)
    if not dual: return pack(1-c[:,0],conditional(c),c)
    def mix(a,b):
        return expit((1-weight)*logit(clip(a))+weight*logit(clip(b)).mean(0))
    p = mix(fresh[:,0],1-old[:,:,0])
    g = .25+.75*mix((fresh[:,1]-.25)/.75,(conditional(old)-.25)/.75)
    return pack(p,g,moments(c,p,g))

def late(d,results,weight):
    from .data import TEST
    audit = provenance(d)
    FOLDER.mkdir(exist_ok=True,parents=True)
    # Verify row-order provenance via the corresponding train and test caches.
    ix = np.flatnonzero(d.Label.notna()&(d.id>=713))
    z = np.load('artifacts/session18_dm/oof_and_test_predictions.npz')
    assert np.array_equal(z['ids_ge'],d.id.values[ix]) and np.array_equal(z['test_ids'],d.id.values[TEST])
    aligned = np.load('artifacts/session17_dm/dm_v10_features_l2_true.npz')
    names = entities(d)[1]
    overlap = []
    for j in range(5):
        a,b = aligned[f'train_idx_{j}'],aligned[f'val_idx_{j}']
        group = {k for i in a for k in names[i]}
        overlap.append(sum(bool(group.intersection(names[i])) for i in b))
    for key in audit:
        audit[key]['legacy_author_overlap_rows'] = overlap if audit[key]['native_author'] else None
    (FOLDER/'audit.json').write_text(json.dumps(audit,indent=2))
    for source,target,field in [('clean','mixed','oof_probs_l1'),('test','test_mixed','test_probs_l1')]:
        old = np.stack([np.load(a['source'])[field] for a in audit.values()]).astype(float)
        assert np.isfinite(old).all() and np.allclose(old.sum(2),1.,atol=1.e-5)
        for head in ['dual','unified']:
            results[target+'_'+head] = blend(results[source+'_'+head],old,weight,head=='dual')
    return audit
