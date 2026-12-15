"""Session 23 orchestration, paired scoring, guarded export and offline replay."""
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import log_loss,roc_auc_score
from threadpoolctl import threadpool_limits
import yaml
from .data import OUT,TEST,splits,records
from .decision import BAND,exact_expected_harmonic_dcg_select,shift,evaluate

SUMMARY = OUT/'ensemble_summary_s23.json'
PRED = OUT/'oof_and_test_predictions_s23.npz'
ARCH = Path('submissions/archive')
PREV = ARCH/'session22_champion_066224.csv'
SHA = 'dff05c572e1001e84e5646f84131e20d162cbff1629768768f86a6b2526dc344'
VENUES = ['cav','kr','lics','lpnmr']

def digest(b):
    return hashlib.sha256(b).hexdigest()

def ranks(ids,p):
    ix = np.lexsort((ids.astype(str),-p))
    return {int(ids[j]):i+1 for i,j in enumerate(ix) if p[j]>0}

def check(ids,prio,zero,venue):
    template = pd.read_csv('data/raw/Submission.csv').id.values
    if not (len(prio)==596 and len(set(ids))==596 and np.array_equal(ids,template)
            and np.isfinite(prio).all() and (prio>=0).all()):
        raise ValueError('Invalid priorities or ID alignment')
    rank = ranks(ids,prio)
    kept = {k:int((prio[venue==k]>0).sum()) for k in VENUES}
    guards = dict(headers=bool(zero.sum()==16 and np.all(prio[zero]==0)),
        lpnmr=bool(kept['lpnmr']/(venue=='lpnmr').sum()<.975),
        band=BAND[0]<=len(rank)/596<=BAND[1])
    return dict(passed=all(guards.values()),guards=guards,kept=len(rank),pct=100*len(rank)/596,
                by_venue=kept)

def serialize(ids,prio):
    return pd.DataFrame(dict(id=ids,priority=prio)).to_csv(
        index=False,lineterminator='\n',float_format='%.12f').encode('ascii')

def publish(data,path):
    if digest(PREV.read_bytes())!=SHA: raise ValueError('S22 archive mismatch')
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)
    if path.resolve()==Path('submissions/submission.csv').resolve():
        path.with_name('submission_hedge.csv').unlink(missing_ok=True)

def replay(path='submissions/submission.csv'):
    summary = json.loads(SUMMARY.read_text(encoding='utf8'))
    with np.load(PRED) as z:
        test = z['test_'+summary['winner']]
        mu = test[:,0]*test[:,1]
        # Recompute membership with the selected utility at single-paper resolution.
        gate = shift(test[:,0],z['venue_test'],summary['prior'],summary['alpha'])
        allowed = np.flatnonzero(~z['force_zero_test'])
        score = mu+summary['decision']['gamma']*gate
        chosen = allowed[np.argsort(-score[allowed],kind='stable')[:summary['decision']['kept']]]
        out = np.zeros_like(mu)
        out[chosen] = 10*mu[chosen]
        if not np.allclose(out,z['priority'],rtol=0,atol=1e-12): raise ValueError('Replay drift')
        forensic = check(z['test_ids'],out,z['force_zero_test'],z['venue_test'])
        if not forensic['passed']: raise ValueError(forensic)
        data = serialize(z['test_ids'],out)
    if digest(data)!=summary['sha256']: raise ValueError('Replay hash mismatch')
    publish(data,path)
    print('Session 23 offline CPU replay',summary['sha256'],forensic)
    return summary['sha256']

def metrics(pred,y,v,zero,ref,trials=1000):
    p,g = pred[:,:2].T
    b = y>1
    result = evaluate(y,p,g,zero,trials=trials)
    result.update(auc=roc_auc_score(b,p),cond=spearmanr(y[b],g[b]).statistic,cal_ll=log_loss(y,pred[:,2:]),
            binary_ll=log_loss(b,p),rho_s21=spearmanr(p*g,ref).statistic,
            venue={k:roc_auc_score(b[v==k],p[v==k]) for k in VENUES})
    return result

def objective(m,l,w):
    return float(w['w_clean10f']*(m['mean']+.5*m['p10']+.35*m['auc']-.50*m['cal_ll'])+
                 w['w_l2_true']*l['mean'])

def compare(d,results,settings,keys):
    ix = np.flatnonzero((d.id>=713)&d.Label.notna())
    y = d.Label.values[ix].astype(int)
    zero = d.is_non_paper_header.to_numpy(bool)
    venues = d.venue.to_numpy(str)
    trials = settings['cv_trials']
    ref = np.load(OUT/'reference_s21.npz')
    assert np.array_equal(d.id.values[ix],ref['ids'])
    mu = ref['oof']@np.arange(5)/4
    board = {k:{layer:metrics(results[layer+'_'+k],y,venues[ix],zero[ix],mu,trials)
                for layer in ('clean','author')} for k in keys}
    for k in ('dual','unified'):
        board[k]['mixed'] = metrics(results['mixed_'+k],y,venues[ix],zero[ix],mu,trials)
    priors = {v:float((y[venues[ix]==v]>1).mean()) for v in VENUES}
    def score(task):
        key,layer,mode = task
        z = results[layer+'_'+key]
        sc = evaluate(y,z[:,0],z[:,1],zero[ix],mode,trials,probs=z[:,2:],
                      draws=settings['mc_cv_draws'] if mode=='band' else 0)
        print(key,layer,mode,round(sc['mean'],6),flush=True)
        return task,sc
    finalist = [k for k in keys if k.startswith(('dual','unified'))]
    tasks = [(k,layer,m) for k in finalist for layer in ['clean','mixed']
             for m in ['mu_prefix','kappa','band','mu_band','kappa_band']]
    tasks += [(k,'author','band') for k in finalist]
    ab = {k:{} for k in finalist}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for (k,layer,m),sc in pool.map(score,tasks):
            ab[k][layer+'_'+m] = sc
    for k in finalist:
        a = ab[k]
        a['score'] = objective({**board[k]['clean'],**a['clean_band']},a['author_band'],settings)
        a['vs_mu'] = a['clean_band']['mean']-a['clean_mu_prefix']['mean']
        a['vs_kappa'] = a['clean_band']['mean']-a['clean_kappa']['mean']
        a['mixed_vs_mu'] = a['mixed_band']['mean']-a['mixed_mu_prefix']['mean']
        a['mixed_vs_kappa'] = a['mixed_band']['mean']-a['mixed_kappa']['mean']
    return board,ab,priors

def choose(d,results,ab,priors,settings):
    v = d.venue.to_numpy(str)[TEST]
    z = d.is_non_paper_header.to_numpy(bool)[TEST]
    ids = d.id.values[TEST]
    rows = []
    for key in sorted(ab,key=lambda k:-ab[k]['score']):
        test = results['test_mixed_'+key]
        p,g = test[:,:2].T
        for alpha in settings['alpha']:
            gate = shift(p,v,priors,alpha)
            pr,audit = exact_expected_harmonic_dcg_select(p,p*g,z,band=BAND,gate=gate,
                draws=settings['mc_test_draws'],seed=42,probs=test[:,2:],detail=True)
            priority = 10*pr
            guards = check(ids,priority,z,v)
            rows.append(dict(key='mixed_'+key,alpha=alpha,decision=audit,forensic=guards,score=ab[key]['score'],
                             priority=priority))
            print(key,alpha,audit['kept'],guards['guards'],flush=True)
    valid = [row for row in rows if row['forensic']['passed']]
    if not valid: raise ValueError([(r['key'],r['forensic']) for r in rows])
    # Primary model choice uses CV. Alignment only changes the test gate and
    # is compared with common predictive draws, preferring zero for ties.
    best = max(valid,key=lambda r:(r['score'],r['decision']['expected'],-r['alpha']))
    priority = best['priority']
    for r in rows: r.pop('priority')
    return best,priority,rows

def finalize(settings):
    from .meta import combine
    from .train import FAMILIES,ROOT
    from .alignment import late
    d = records()
    ix = np.flatnonzero((d.id>=713)&d.Label.notna())
    with threadpool_limits(1):
        results,audit,wall = combine(d,FAMILIES+['contrast'])
        legacy = late(d,results,settings['late_weight'])
        keys = [k[6:] for k in results if k.startswith('clean_')]
        board,ab,prior = compare(d,results,settings,keys)
        best,priority,grid = choose(d,results,ab,prior,settings)
    key = best['key']
    y = d.Label.values[ix].astype(int)
    raw = serialize(d.id.values[TEST],priority)
    feat = {}
    routing = {}
    for tag,tr,va in splits():
        with np.load(OUT/f'dm_v23_{tag}.npz') as m:
            feat[tag] = dict(delta=float(m['delta']),n_features=len(m['cols']),seconds=float(m['seconds']))
            assert feat[tag]['delta']==0.
        with np.load(ROOT/f'{tag}_lgbm_1.npz') as m:
            routing[tag] = m['route'].tolist()
    summary = dict(session='session23_ld1',single_best_submission_only=True,zero_llm=True,api_calls=0,
        winner=key,alpha=best['alpha'],decision=best['decision'],sha256=digest(raw),forensic=best['forensic'],
        prior=prior,board=board,ablation=ab,grid=grid,features=feat,meta=audit,wall=wall,route=routing,
        pilots=json.loads((OUT/'guards.json').read_text()),legacy=legacy,
        settings=settings,delta_oof=max(a['delta_oof'] for a in audit.values()),
        stage2_max=max(a['stage2_share'] for a in audit.values()))
    assert summary['stage2_max']<=.35000001
    with (OUT/'pred.tmp').open('wb') as f:
        np.savez_compressed(f,**results,ids_ge=d.id.values[ix],y_ge=y,venue_ge=d.venue.to_numpy(str)[ix],
            force_zero_ge=d.is_non_paper_header.to_numpy(bool)[ix],test_ids=d.id.values[TEST],
            venue_test=d.venue.to_numpy(str)[TEST],force_zero_test=d.is_non_paper_header.to_numpy(bool)[TEST],
            oof_probs=results[key][:,2:],test_probs=results['test_'+key][:,2:],priority=priority)
    (OUT/'pred.tmp').replace(PRED)
    SUMMARY.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    replay()
    from .report import write_report
    write_report()
    return summary

def run(args):
    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf8'))
    if args.seed!=42 or not cfg['single_best_submission_only']: raise ValueError('Session 23 uses seed 42 and one export')
    settings = cfg['selection']
    assert tuple(settings['band'])==BAND and settings['stage2_cap']==.35
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false')
    cpu = args.profile in ('laptop','cpu') or getattr(args,'force_cpu',False) or getattr(args,'device','auto')=='cpu'
    if args.mode=='evaluate':
        out_path = getattr(args,'output',None) or 'submissions/submission.csv'
        replay(out_path)
    elif args.mode=='report':
        from .report import write_report
        write_report()
    else:
        from . import discovery,data,features,encoders,train,contrast
        discovery.audit()
        data.run(cpu)
        if not all((OUT/f'dm_v23_{tag}.npz').exists() for tag,_,_ in splits()): features.run()
        encoders.run(cpu)
        train.run(cpu=cpu)
        if not all((train.ROOT/f'{tag}_contrast_1.npz').exists() for tag,_,_ in splits()): contrast.run()
        finalize(settings)
    return 0

if __name__=='__main__':
    finalize(yaml.safe_load(Path('configs/session23_ld1.yaml').read_text(encoding='utf8'))['selection'])
