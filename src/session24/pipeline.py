"""Select and lock one Session 24 export. Evaluation requires only portable data."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from src.session23.pipeline import ARCH,check,serialize,digest,ranks
from .inputs import ROOT,MODELS,SOURCES,SEVEN,LEGEND
from .decision import select,value,beats,GAMMAS,PENALTIES,ALPHAS,COUNTS
from .fusion import DUAL,UNIFIED,HALF,LATE,CAP

PREV=ARCH/'session23_ld1_066842.csv'
SHA23='2181ccd4cb25614bcc03bd6b170cdaa0c8f625aac111e6c8515d12b6f2efcf17'
LOCK=ARCH/'session24_last_dance_final.csv'
LIVE=Path('submissions/submission.csv')
SUMMARY=ROOT/'ensemble_summary_s24.json'
PRED=ROOT/'oof_and_test_predictions_s24.npz'
GRID=ROOT/'grid_s24.csv'
BASES={'S23':PREV,'S16H':ARCH/'session16_hedge_066810.csv','S13H':ARCH/'session13_hedge_066876.csv'}
CONFIG=Path('configs/session24_last_dance.yaml')
FIELDS=['gamma','penalty','alpha','k']

def compare(ids,priority):
    rank=ranks(ids,priority)
    diffs={}
    for key,path in BASES.items():
        frame=pd.read_csv(path)
        assert np.array_equal(ids,frame.id)
        old=frame.priority.values
        original=ranks(ids,old)
        shared=(priority>0)&(old>0)
        added=sorted(rank.keys()-original.keys(),key=rank.get)
        removed=sorted(original.keys()-rank.keys(),key=original.get)
        newtop={k for k,i in rank.items() if i<=60}
        oldtop={k for k,i in original.items() if i<=60}
        diffs[key]=dict(spearman=spearmanr(priority,old).statistic,
            shared_spearman=spearmanr(priority[shared],old[shared]).statistic,
            added=added,dropped=removed,changes=len(added)+len(removed),common=int(shared.sum()),
            top60_added=sorted(newtop-oldtop,key=rank.get),top60_dropped=sorted(oldtop-newtop,key=original.get))
    return diffs

def choose(rows):
    legal=[r for r in rows if r['guards'] and beats(r)]
    if not legal: raise ValueError('No model clears all four S23 metrics and forensic checks')
    return max(legal,key=lambda r:(value(r),-r['alpha'],-r['penalty'],-r['gamma']))

def reconstruct(z,best):
    priority,u=select(z['test'],z['sigma_test'],z['venue_test'],z['force_zero_test'],
                      z['prior_test'],*[best[k] for k in FIELDS])
    ids=z['test_ids']
    audit=check(ids,priority,z['force_zero_test'],z['venue_test'])
    if not (audit['passed'] and audit['kept']==best['k'] and audit['kept'] in COUNTS and beats(best)):
        raise ValueError('Selection contract failed')
    return serialize(ids,priority),audit,priority,u

def publish(data):
    if digest(PREV.read_bytes())!=SHA23: raise ValueError('S23 archive changed')
    if not LOCK.exists():
        with LOCK.open('xb') as f: f.write(data)
    if LOCK.read_bytes()!=data: raise ValueError('Locked S24 bytes differ. Archive preserved.')
    tmp=LIVE.with_suffix('.s24.tmp')
    tmp.write_bytes(data)
    tmp.replace(LIVE)
    LIVE.with_name('submission_hedge.csv').unlink(missing_ok=True)

def replay():
    summary=json.loads(SUMMARY.read_bytes())
    if digest(PRED.read_bytes())!=summary['bundle_sha256']: raise ValueError('Bundle hash mismatch')
    with np.load(PRED) as z:
        data,audit,priority,u=reconstruct(z,summary['best'])
        if not np.allclose(priority,z['priority'],rtol=0,atol=1.e-12): raise ValueError('Priority mismatch')
    if digest(data)!=summary['sha256'] or audit!=summary['forensic']: raise ValueError('Offline drift')
    publish(data)
    print('Offline Session 24 verified',digest(data),audit)
    return digest(data)

def final(name='grand',publish_live=False):
    from .bench import strict,encoder_summary
    z=dict(np.load(SOURCES))
    ft,author,models=encoder_summary(z)
    if not models or len(models)!=3: raise ValueError('Missing pilot')
    strict_arrays,checks=strict(z,ft,author)
    bundle=dict(np.load(ROOT/f'{name}_meta.npz'))
    record=json.loads((ROOT/f'{name}_grid.json').read_bytes())
    assert set(ft)==set(record['audit']['stage1']['inputs'][2:])-set(LEGEND)
    rows=[dict(model=k,share=record['shares'][k],**r) for k,group in record['grid'].items() for r in group]
    assert len(rows)==len(record['shares'])*288 and max(r['share'] for r in rows)<=CAP+1.e-9
    best=choose(rows)
    key=best['model']
    shortlist={}
    for family in (DUAL,UNIFIED,LATE,HALF):
        part=[r for r in rows if r['model'].split('__')[0]==family]
        qualify=[r for r in part if r['guards'] and beats(r)]
        shortlist[family]=dict(top=max(part,key=value),valid=choose(qualify) if qualify else None)
    selected=bundle[key]
    data_keys=['ids_ge','y_ge','years','venue_ge','venue_test','force_zero_ge','force_zero_test',
               'test_ids','sigma','sigma_test','sigma_author']
    out={k:z[k] for k in data_keys}
    out.update(prior=bundle['prior'],prior_test=bundle['prior_test'],oof=selected[:-596],test=selected[-596:],
               oof_probs=selected[:-596,2:],test_probs=selected[-596:,2:])
    out.update(strict_arrays)
    out.update({'model_'+k:bundle[k] for k in record['shares']})
    with np.load('artifacts/session23_ld1/oof_and_test_predictions_s23.npz') as orig:
        for prefix,field in [('clean','sigma_members'),('test','sigma_test_members')]:
            out[field]=np.stack([orig[f'{prefix}_{k}'][:,0] for k in SEVEN],axis=0)
    data,audit,pr,u=reconstruct(out,best)
    out.update(priority=pr,utility=u)
    if publish_live and LOCK.exists() and LOCK.read_bytes()!=data: raise ValueError('S24 is locked')
    boundary=(out['oof'][:,0]>=.48)&(out['oof'][:,0]<=.65)
    median=float(np.median(z['sigma'][boundary]))
    boundary_stats=[]
    for mask in [boundary&(z['sigma']<=median),boundary&(z['sigma']>median)]:
        boundary_stats.append(dict(n=int(mask.sum()),worth=float((z['y_ge'][mask]>1).mean()),
                                   sigma=float(z['sigma'][mask].mean())))
    comp=compare(z['test_ids'],pr)
    # Choose diversity only among previously scored pure non-generative entries.
    second=max(['S23','S16H'],key=lambda s:(comp[s]['changes'],-comp[s]['spearman']))
    other=[r for r in rows if r['model']==key]
    penalties=[next(r for r in other if all(r[k]==best[k] for k in ['gamma','k','alpha'])
                    and r['penalty']==l) for l in PENALTIES]
    free=[max((r for r in other if r['penalty']==l and r['guards']),key=value,default=None) for l in PENALTIES]
    audit_meta=record['audit']
    delta=max(r['delta_oof'] for a in audit_meta.values() for r in a['folds'])
    offsets=max(r['non_lpnmr_max_abs_diff'] for a in audit_meta.values() for r in a['folds'])
    assert delta==offsets==0.
    summary=dict(session='session24_last_dance',single_best_submission_only=True,zero_llm=True,
        api_calls=0,sha256=digest(data),archive_s23=SHA23,strict=checks,models=models,
        architecture=shortlist,meta=audit_meta,best=best,delta_oof=delta,non_lpnmr_max_abs_diff=offsets,
        legacy_gbdt_share=0.,stage2_max=max(record['shares'].values()),forensic=audit,
        diversity=comp,recommended=['S24',second],sigma_median=median,boundary=boundary_stats,
        fixed_penalty=penalties,reoptimized_penalty=free,cutoff=float(u[pr>0].min()),
        grid_count=len(rows),eligible=sum(r['guards'] and beats(r) for r in rows),
        fit_sources=json.loads((ROOT/'sources.json').read_bytes()))
    if name!='control':
        control=json.loads((ROOT/'control_grid.json').read_bytes())
        summary['no_ft']=choose([dict(model=k,**r) for k,rs in control['grid'].items() for r in rs])
        summary['no_ft_audit']=control['audit']
    print('Selected',best,'SHA',digest(data),'second',second)
    if not publish_live: return summary
    pd.DataFrame(rows).to_csv(GRID,index=False,lineterminator='\n')
    with PRED.with_suffix('.tmp').open('wb') as f: np.savez_compressed(f,**out)
    PRED.with_suffix('.tmp').replace(PRED)
    summary.update(bundle_sha256=digest(PRED.read_bytes()),grid_sha256=digest(GRID.read_bytes()))
    SUMMARY.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    replay()
    return summary

def run(args):
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
    cfg=yaml.safe_load(Path(args.config).read_text(encoding='utf8'))
    opt=cfg['selection']
    if not (cfg['single_best_submission_only'] and args.seed==cfg['seed']==42 and cfg['stage2_cap']==CAP
            and not cfg['legacy_stage2_gbdt'] and cfg['fold0_guard']==.780 and cfg['full_guard']==.785
            and tuple(opt['gamma'])==GAMMAS and tuple(opt['penalty'])==PENALTIES and tuple(opt['alpha'])==ALPHAS
            and opt['count_range']==[325,332] and opt['trials']==1000):
        raise ValueError('Incompatible S24 settings')
    if args.mode=='evaluate':
        replay()
    elif args.mode=='report':
        from .report import write
        write()
    elif args.mode in ('train','full'):
        from .bench import encoder_summary,benchmark
        from .inputs import prepare
        def job(module,*options):
            subprocess.run([sys.executable,'-m','src.session24.'+module,*options],check=True)
        cpu=args.profile=='laptop' or args.force_cpu
        if not SOURCES.exists(): prepare()
        if not (ROOT/'paired/paired_oof.npz').exists():
            job('paired','cpu')
            job('paired','laptop' if cpu else 'gpu')
            job('paired','stack')
        if not (MODELS/'completed.json').exists(): job('llrd',*(['--cpu'] if cpu else []))
        z=dict(np.load(SOURCES))
        ft,_,_=encoder_summary(z)
        benchmark(z,{},'control')
        if ft: benchmark(z,ft,'grand')
        final('grand' if ft else 'control',publish_live=True)
    else: raise ValueError(args.mode)
    return 0
