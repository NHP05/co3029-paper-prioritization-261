"""Session 23 uses offline data, explicit group partitions and one final export."""
import ast
import hashlib
import json
from pathlib import Path
import os
import socket
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from src.session23.data import OUT,TEST,N,entities,records,splits,MODELS
from src.session23.decision import exact_expected_harmonic_dcg_select,shift
from src.session23.pipeline import PREV,SHA,PRED,SUMMARY,check,replay
from src.session23.alignment import LEGACY,blend
from src.session23.train import ROOT,FAMILIES
from src.session23.meta import stack

def offline(*args,**kwargs):
    raise AssertionError('Unexpected network request')

def test_local_only_and_model_allowlist(monkeypatch,tmp_path):
    monkeypatch.setattr(socket.socket,'connect',offline)
    monkeypatch.setattr(socket,'create_connection',offline)
    assert set(MODELS)=={'m3','arctic','specter','e5','ce'}
    assert set(LEGACY)=={'compact','bge','persona','pair','rag'}
    for f in Path('src/session23').glob('*.py'):
        tree = ast.parse(f.read_text(encoding='utf8'))
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                assert not {a.name.split('.')[0] for a in node.names}.intersection(
                    {'requests','httpx','urllib','openai','anthropic','google','socket'})
            if isinstance(node,ast.ImportFrom):
                assert not any(k in (node.module or '') for k in ('frontier','openai','google','httpx','llm_'))
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='from_pretrained':
                assert any(k.arg=='local_files_only' and ast.literal_eval(k.value) is True for k in node.keywords)
            if isinstance(node,ast.Constant) and isinstance(node.value,str):
                assert 'frontier_llm_rubric' not in node.value
    a = json.loads(SUMMARY.read_text())
    assert a['zero_llm'] and a['api_calls']==0
    assert replay(tmp_path/'replay.csv')==a['sha256']

def test_no_outer_group_overlap_and_audits():
    d = records()
    _,oa = entities(d)
    a = json.loads(SUMMARY.read_text())
    ids = d.id.values
    groups = d.duplicate_group.values
    parts = {'f10':[],'l2t':[]}
    for name,t,v in splits():
        parts[name[:3]].extend(v.tolist())
        assert ids[v].min()>=713
        assert not set(groups[t]).intersection(groups[v])
        if name.startswith('l2t'):
            assert not {k for i in t for k in oa[i]}.intersection(k for i in v for k in oa[i])
        with np.load(OUT/f'dm_v23_{name}.npz') as z:
            assert z['delta']==0 and a['features'][name]['delta']==0
            assert set(z['part'][t])==set(range(5)) and (z['part'][v]==-1).all()
            assert all('loo_' not in c.lower() for c in z['cols'])
            x = z['x']
            cols = np.char.startswith(z['cols'],'lag')|np.char.startswith(z['cols'],'neighbor')
            assert np.all(x[d.venue.values=='lics'][:,cols]==0)
            assert z['nested'].shape==(5,*x.shape) and np.isfinite(x).all()
        assert a['meta'][name]['delta_oof']==0
        assert a['meta'][name]['non_lpnmr_max_abs_diff']==0
        assert a['meta'][name]['stage2_share']<=.35000001
        for family in FAMILIES:
            for stage in (1,2):
                m = np.load(ROOT/f'{name}_{family}_{stage}.npz')
                assert np.array_equal(m['tr'],t) and np.array_equal(m['va'],v)
                for pred in [m['inner'],m['pred']]:
                    assert np.isfinite(pred).all() and np.allclose(pred[:,2:].sum(1),1.,atol=1e-5)
                    assert ((pred[:,1]>=.25)&(pred[:,1]<=1.)).all()
    for ix in parts.values():
        assert np.array_equal(sorted(ix),np.where(ids[:N]>=713)[0])

def test_perturb_meta_replay_and_legacy_isolation():
    from threadpoolctl import threadpool_limits
    d = records()
    fold = next(splits())
    with threadpool_limits(1):
        out,a,_ = stack(d,fold,FAMILIES+['contrast'])
    z = np.load(PRED)
    loc = np.searchsorted(z['ids_ge'],d.id.values[fold[2]])
    assert a['delta_oof']==0.
    for h in ['dual','unified']:
        assert np.allclose(out[h][:len(loc)],z['clean_'+h][loc],atol=1.e-9)
    # Frozen predictions contribute at the final row only. No training data
    # or labels are arguments to blend().
    a = json.loads(SUMMARY.read_text())
    assert all(not m['included_in_clean_stacker'] for m in a['legacy'].values())
    assert a['settings']['late_weight']==.8
    oof = np.stack([np.load(a['legacy'][k]['source'])['oof_probs_l1'] for k in LEGACY]).astype(float)
    old = np.stack([np.load(a['legacy'][k]['source'])['test_probs_l1'] for k in LEGACY]).astype(float)
    for k in ['dual','unified']:
        assert np.array_equal(blend(z['clean_'+k],oof,.8,k=='dual'),z['mixed_'+k])
        assert 'author_mixed_'+k not in z
        fresh = z['test_'+k]
        x = blend(fresh,old,.8,k=='dual')
        assert np.array_equal(x,z['test_mixed_'+k])
        changed = old.copy()
        changed[:,0] = changed[:,0,::-1]
        assert np.array_equal(x[1:],blend(fresh,changed,.8,k=='dual')[1:])

def test_decision_precision_order_and_seed():
    p = np.array([.9,.6,.7,.93,.22,.5])
    mu = p*np.array([.42,.99,.65,.7,.3,.58])
    mask = np.array([0,0,0,1,0,0],bool)
    a = exact_expected_harmonic_dcg_select(p,mu,mask,3)
    assert np.array_equal(a,exact_expected_harmonic_dcg_select(p,mu,mask,3))
    assert not a[3] and np.array_equal(a[a>0],mu[a>0])
    assert not exact_expected_harmonic_dcg_select(p,mu,np.ones(6,bool)).any()
    with pytest.raises(ValueError): shift(p,np.array(['a']*6),{'a':.5},.31)
    z = np.load(PRED)
    summary = json.loads(SUMMARY.read_text())
    test = z['test_'+summary['winner']]
    p,g=test[:,:2].T
    gate=shift(p,z['venue_test'],summary['prior'],summary['alpha'])
    x,detail=exact_expected_harmonic_dcg_select(p,p*g,z['force_zero_test'],band=(.538,.558),
        gate=gate,draws=summary['decision']['draws'],probs=test[:,2:],detail=True)
    assert np.array_equal(10*x,z['priority'])
    assert set(k[1] for k in detail['scores'])==set(range(321,333))
    for head in ['dual','unified']:
        for split in ['clean','mixed']:
            for policy in ['mu_band','kappa_band','band']:
                score=summary['ablation'][head][split+'_'+policy]
                assert .538<=score['kept']<=.558
                assert score['trials']==1000

def test_single_live_file_and_laptop_reproduction(tmp_path):
    # The S24 live CSV has its own parity test. Replay S23 against its locked bytes.
    sub=Path('submissions/archive/session23_ld1_066842.csv')
    assert hashlib.sha256(PREV.read_bytes()).hexdigest()==SHA
    assert not Path('submissions/submission_hedge.csv').exists()
    live=pd.read_csv(sub)
    z=np.load(PRED)
    assert live.columns.tolist()==['id','priority']
    assert check(live.id.values,live.priority.values,z['force_zero_test'],z['venue_test'])['passed']
    assert hashlib.sha256(sub.read_bytes()).hexdigest()==json.loads(SUMMARY.read_text())['sha256']
    assert hashlib.sha256(sub.read_bytes()).hexdigest()=='2181ccd4cb25614bcc03bd6b170cdaa0c8f625aac111e6c8515d12b6f2efcf17'
    # Run actual CLI in an isolated working directory, with no existing live CSV.
    import shutil
    root=Path.cwd()
    for file in [PREV,PRED,SUMMARY,Path('data/raw/Submission.csv'),Path('configs/session23_ld1.yaml')]:
        (tmp_path/file).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(file,tmp_path/file)
    (tmp_path/'sitecustomize.py').write_text('import socket\ndef block(*a,**k): raise RuntimeError("offline")\nsocket.socket.connect=block\n')
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1','HF_HUB_OFFLINE':'1','PYTHONPATH':str(tmp_path),
         'PYTHONUTF8':'1','GEMINI_API_KEY':'','GOOGLE_API_KEY':'','OPENAI_API_KEY':''}
    subprocess.run([sys.executable,str(root/'main.py'),'--mode','evaluate','--profile','laptop',
                    '--config','configs/session23_ld1.yaml','--seed','42'],cwd=tmp_path,env=env,check=True)
    assert (tmp_path/'submissions/submission.csv').read_bytes()==sub.read_bytes()
    assert not (tmp_path/'submissions/submission_hedge.csv').exists()
