"""Reconstruct S16 hedge only, plus a residual-free version for production."""
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from src.optimization import caruana_ensemble as old
from src.session24.inputs import SOURCES, p7, scores
from src.optimization import s21_pure_dm_tabicl_ensemble as cache

ROOT=Path('artifacts/session25_ld3')

def prepare():
    z=dict(np.load(SOURCES))
    hist=json.loads(Path('artifacts/session16_dm/ensemble_summary.json').read_bytes())
    cfg=old.load_session16_dm_settings(old.load_config(),config_path='configs/session16_dm.yaml')
    opt=cfg['optimization_s16_dm']
    keys=hist['hedge_pool_models']
    assert hist['hedge_pool_mode']=='dm_v9_pure_nonllm_full'
    assert hist['hedge_strategy']=='l2_logit_stacker_probs_only'
    assert keys==opt['pool_modes'][hist['hedge_pool_mode']]
    y=z['y_ge']
    strata=[f'{v}_{i}' for v,i in zip(z['venue_ge'],y)]
    def cal(x,y,seed=42):
        return old._fit_calibration_inner_oof(x,y,calibration_mode='vector_temp_bias',
            bias_l2_grid=tuple(opt['vector_bias_l2_grid']),n_inner_folds=5,seed=seed)[:2]
    result={}
    for name in ('clean','reference'):
        names=[k for k in keys if name=='reference' or 'residual' not in k]
        data=[]
        for k in names:
            obj=cache.load_model_result(k,cache._find_model_dir(k,cfg['model_search_dirs']))
            data.append(np.vstack([old._probs_to_centered_logits(old._normalize_probs(p))
                for p in (obj.oof_probs_l1,obj.test_probs_l1)]))
        inputs=np.stack(data)
        x=np.hstack(data)
        raw=np.zeros((len(y),5))
        oof=np.zeros_like(raw)
        test=np.zeros((596,5))
        for j,(t,v) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(y,strata)):
            lr,_,inner=old.fit_l2_logit_stacker_probs_only(inputs[:,t],y[t],
                c_grid=opt['logit_stacker_probs_only']['C_grid'],seed=42+j,return_inner_oof=True)
            raw[v]=old._normalize_probs(lr.predict_proba(x[v]))
            oof[v]=old._apply_temperature_and_bias(raw[v],*cal(inner,y[t],42+j))
            test+=old._normalize_probs(lr.predict_proba(x[-596:]))/5
        temp,bias=cal(raw,y)
        a=scores(p7(oof),y)
        print(name,a,temp,flush=True)
        if name=='reference':
            assert abs(a['auc']-hist['nested_hedge']['binary_auc'])<1e-6
            assert abs(a['cal_ll']-hist['nested_hedge']['logloss_cal'])<1e-6
            assert abs(temp-hist['hedge_temperature'])<1e-5
        result[name]=p7(np.vstack([oof,old._apply_temperature_and_bias(test,temp,bias)]))
        result[name+'_names']=names
    np.savez_compressed(ROOT/'hedge.npz',**result)

if __name__=='__main__':
    with threadpool_limits(1): prepare()
