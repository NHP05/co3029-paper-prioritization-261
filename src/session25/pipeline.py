"""Verified replay and fixed membership rules. No GPU or model cache required."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from src.session23.pipeline import ARCH,ranks,digest,serialize
from src.session24.decision import select,VENUES

ROOT=Path('artifacts/session25_ld3')
PRED=ROOT/'oof_and_test_predictions_s25.npz'
SUMMARY=ROOT/'ensemble_summary_s25.json'
LIVE=Path('submissions/submission.csv')
LOCK=ARCH/'session25_ld3_final.csv'
CONFIG=Path('configs/session25_ld3.yaml')
ARCHIVES={
    'session24_ld2_066528.csv':'5fdd98b73cf053fb2f58aaaf2547cb7ccff57cebd9e6514705a3c2c997af13a2',
    'session23_ld1_066842.csv':'2181ccd4cb25614bcc03bd6b170cdaa0c8f625aac111e6c8515d12b6f2efcf17',
    'session16_hedge_066810.csv':'91d20d8051e3213c9149c6ba1b3026ae1baed47da8b2f5aa83c5bac923f26681'}

def config(path=CONFIG):
    c=yaml.safe_load(Path(path).read_bytes())
    if not (c['session25_ld3'] and c['single_best_submission_only'] and not c['llm']
            and not c['api_calls'] and not c['legacy_stage2_gbdt'] and c['seed']==42
            and c['paired_seeds']==[42,1042,2042] and c['author_seed']==42
            and c['selection']==dict(gamma=[0,.35,.628,.8],alpha=[0,.15],count_range=[325,332],
                trials=1000,minimum_clean10=.12,cav_rank_cap=55,kr_rank_cap=65,lpnmr_cap=36)):
        raise ValueError('Unexpected S25 configuration')
    return c['selection']

def verify(z):
    ids=z['test_ids']
    if not (len(set(ids))==len(ids)==596 and np.array_equal(ids,pd.read_csv('data/raw/Submission.csv').id)):
        raise ValueError('Template order')
    for k,h in ARCHIVES.items():
        if digest((ARCH/k).read_bytes())!=h: raise ValueError(k)

def audit(z,pr):
    ids=z['test_ids']
    v=z['venue_test']
    zero=z['force_zero_test']
    rank=ranks(ids,pr)
    kept={k:int((pr[v==k]>0).sum()) for k in VENUES}
    guards=dict(values=bool(len(pr)==596 and np.isfinite(pr).all() and (pr>=0).all()),
                headers=bool(zero.sum()==16 and np.all(pr[zero]==0)),
                count=325<=len(rank)<=332,lpnmr=bool((v=='lpnmr').sum()==37 and kept['lpnmr']<=36))
    return dict(passed=all(guards.values()),guards=guards,kept=len(rank),by_venue=kept)

def export(z,x,b):
    return select(x,np.zeros(596),z['venue_test'],z['force_zero_test'],z['prior_test'],
                  b['gamma'],0.,b['alpha'],b['k'])[0]

def replay():
    a=json.loads(SUMMARY.read_bytes())
    if digest(PRED.read_bytes())!=a['bundle_sha256']: raise ValueError('Prediction checksum')
    with np.load(PRED) as src:
        z={k:src[k] for k in ('test_ids','test','venue_test','force_zero_test','prior_test')}
    verify(z)
    pr=export(z,z['test'],a['best'])
    audit_result=audit(z,pr)
    if not audit_result['passed'] or audit_result!=a['best']['audit']: raise ValueError('Forensic guard')
    data=serialize(z['test_ids'],pr)
    if digest(data)!=a['sha256']: raise ValueError('Replay drift')
    if LOCK.exists() and LOCK.read_bytes()!=data: raise ValueError('Immutable lock mismatch')
    if not LOCK.exists():
        with LOCK.open('xb') as out: out.write(data)
        LOCK.chmod(0o444)
    if LIVE.exists() and digest(LIVE.read_bytes()) not in [a['sha256'],ARCHIVES['session24_ld2_066528.csv']]:
        raise ValueError('Unrecognized live submission')
    tmp=LIVE.with_suffix('.tmp')
    tmp.write_bytes(data)
    tmp.replace(LIVE)
    print('Session 25 SHA-256',digest(LIVE.read_bytes()),audit_result)
    return a['sha256']

def run(args):
    config(args.config)
    if args.mode=='evaluate':
        replay()
    elif args.mode in ('train','full'):
        import subprocess,sys
        for m in ['train','hedge','fit','choose']:
            subprocess.run([sys.executable,'-m','src.session25.'+m],check=True)
    elif args.mode=='report':
        from .report import write
        write()
    else: raise ValueError(args.mode)
    return 0
