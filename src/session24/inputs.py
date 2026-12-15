"""Frozen supervised sources are late inputs only. No raw text leaves this machine."""
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,log_loss
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from src.session23.data import records,TEST
from src.session23.alignment import LEGACY
from src.session23.meta import conditional
from src.session23.pipeline import PRED as ORIGINAL

ROOT=Path('artifacts/session24_last_dance')
MODELS=ROOT/'models'
SOURCES=ROOT/'inputs.npz'
SEVEN=['lgbm_2','hist_2','cat_1','kernel_2','neural_2','tabicl_2','contrast_1']
TABULAR=['dense_v2_ord_compact','catboost_v5_ordinal_deepv3','lgbm_v12_domain_routed_tabular',
         'tabicl_v2_pure_dm_v12','tabicl_v2_stage2_nonllm']
LEGEND=[m for _,m in LEGACY.values()]+TABULAR

def p7(c):
    return np.column_stack([1-c[:,0],conditional(c),c])

def scores(x,y):
    pos=y>1
    return dict(auc=roc_auc_score(pos,x[:,0]),cond=spearmanr(y[pos],x[pos,1]).statistic,
                cal_ll=log_loss(y,x[:,2:]))

def prepare():
    from src.optimization import s21_pure_dm_tabicl_ensemble as old
    ROOT.mkdir(parents=True,exist_ok=True)
    d=records()
    tr=d[(d.id>=713)&d.Label.notna()]
    te=d.iloc[TEST]
    y=tr.Label.to_numpy(int)
    a=json.loads(Path('artifacts/session21_dm/ensemble_summary.json').read_bytes())['best_pool1_at_k1']
    cfg=old.load_session21_dm_settings(old.load_config(),config_path='configs/session21_dm.yaml')
    opt=cfg['optimization_s21_dm']
    names=opt['pool_modes'][a['pool']]
    assert a['pool']=='dm_v13_pure_nonllm_stage1_plus_tabicl'
    assert not set(names)&set(opt['stage2_model_names'])
    assert set(names)<=set(LEGEND+['catboost_v11_dm_ordinal_struct','resnet_tabular_v9_hdg_loss'])
    z=np.load(ORIGINAL)
    assert np.array_equal(z['ids_ge'],tr.id) and np.array_equal(z['test_ids'],te.id)
    assert np.array_equal(z['y_ge'],y)
    result={k:z[k] for k in ('ids_ge','test_ids','venue_ge','venue_test','y_ge','force_zero_test','force_zero_ge')}
    result.update(years=np.r_[tr.year.values,te.year.values],group=tr.duplicate_group.values)
    for layer,field in [('clean','sigma'),('author','sigma_author'),('test','sigma_test')]:
        result[field]=np.std([z[layer+'_'+k][:,0] for k in SEVEN],axis=0)
    for k in ('dual','unified'):
        result[k]=np.vstack([z['clean_'+k],z['test_'+k]])
        result['author_'+k]=z['author_'+k]
        result['mixed_'+k]=np.vstack([z['mixed_'+k],z['test_mixed_'+k]])
    loaded={}
    provenance={}
    for k in dict.fromkeys(LEGEND+names):
        folder=old._find_model_dir(k,cfg['model_search_dirs'])
        obj=old.load_model_result(k,folder)
        l2=folder/f'{k}_l2_true.npz'
        file=folder/f'{k}.npz'
        c=np.vstack([obj.oof_probs_l1,obj.test_probs_l1]).astype(float)
        assert c.shape==(2377,5) and np.isfinite(c).all() and np.allclose(c.sum(1),1,atol=1e-5)
        auc=roc_auc_score(y>1,1-c[:len(y),0])
        assert abs(auc-json.loads(file.with_suffix('.json').read_bytes())['metrics_l1']['binary_auc'])<.001
        provenance[k]=dict(path=file.as_posix(),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),auc=auc,
                           native_old_author=l2.exists())
        if k in LEGEND: result[k]=p7(c)
        if k not in names: continue
        loaded[k]=dict(name=k,family=obj.family,p_l1=old._sanitize_p5(obj.oof_probs_l1),
            p_te=old._sanitize_p5(obj.test_probs_l1),p_l2=old._sanitize_p5(obj.oof_probs_l2),
            p_l2t=old._sanitize_p5(np.load(l2)['oof_probs_l2_true'] if l2.exists() else obj.oof_probs_l2))
    with threadpool_limits(1):
        anchor=old._run_pool_nested_cv(a['pool'],names,loaded,stage2_set=set(opt['stage2_model_names']),
             stage2_cap=.2,y_ge=y,ids_ge=tr.id.values,fzm_ge=z['force_zero_ge'],venues_ge=tr.venue.values,
             years_ge=tr.year.values,venues_te=te.venue.values,years_te=te.year.values,
             strata_ge=np.array([f'{v}_{int(t>1)}' for v,t in zip(tr.venue,y)],object),
             opt_cfg=opt,seed=42)['cells'][a['strategy']]
    result['s21_stage1']=p7(np.vstack([anchor['_oof_probs'],anchor['_test_probs']]))
    s=scores(result['s21_stage1'][:len(y)],y)
    assert abs(s['auc']-a['l1_at_k1']['binary_auc'])<1.e-5 and abs(s['cal_ll']-a['l1_at_k1']['cal_ll'])<1.e-5
    assert anchor['stage2_share_max']==0.
    print('S21 stage 1',s,flush=True)
    provenance['s21_stage1']=dict(pool=names,strategy=a['strategy'],stage2=0,**s)
    (ROOT/'sources.json').write_text(json.dumps(provenance,indent=2))
    np.savez_compressed(SOURCES,**result)

if __name__=='__main__': prepare()
