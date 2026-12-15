"""Offline recovery of S21's analytic baseline and training-error audit."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import CountVectorizer

OUT = Path("artifacts/session23_ld1")
EXT = Path("data/external")
CLEAN = Path("artifacts/session20_fast")
N = 2494
TEST = np.arange(N, N+596)

def records():
    parts = []
    for part, name in [('train','train'), ('test','Test')]:
        raw = pd.read_csv(f'data/raw/{name}.csv')
        df = pd.read_parquet(CLEAN/f'{part}_clean_v20.parquet')
        for key in ['id','year','venue'] + (['Label'] if part=='train' else []):
            assert np.array_equal(raw[key],df[key])
        parts.append(df)
    d = pd.concat(parts, ignore_index=True)
    assert d.id.is_unique and np.array_equal(d.id.values[TEST],pd.read_csv('data/raw/Submission.csv').id)
    for name in ['scholarly_enrichment','deep_scholarly_v3','deep_scholarly_v4',
                 'deep_scholarly_v5_struct','dblp_official_tracks_v22']:
        frame = pd.read_parquet(EXT/f'{name}.parquet')
        frame.id = frame.id.astype(int)
        d = d.merge(frame[['id', *frame.columns.difference(d.columns)]], on='id',validate='1:1')
    cats = pd.read_parquet(CLEAN/'s20_categorical_meta.parquet')
    assert np.array_equal(cats.venue_cat,d.venue)
    return pd.concat([d,cats[['sub_venue_cat','dblp_subblock_id']]],axis=1)

def recover(d):
    path = OUT/'reference_s21.npz'
    if path.exists():
        return np.load(path)['oof']
    import src.optimization.s21_pure_dm_tabicl_ensemble as s
    cfg = s.load_session21_dm_settings(s.load_config(), config_path='configs/session21_dm.yaml')
    opt = cfg['optimization_s21_dm']
    win = json.loads(Path('artifacts/session21_dm/ensemble_summary.json').read_text())['winning_cell_at_k1']
    models = opt['pool_modes'][win['pool']]
    loaded = {}
    for name in models:
        folder = s._find_model_dir(name,cfg['model_search_dirs'])
        obj = s.load_model_result(name,folder)
        path2 = folder/f'{name}_l2_true.npz'
        loaded[name] = dict(name=name,family=obj.family,p_l1=s._sanitize_p5(obj.oof_probs_l1),
                            p_te=s._sanitize_p5(obj.test_probs_l1),p_l2=s._sanitize_p5(obj.oof_probs_l2),
                            p_l2t=s._sanitize_p5(np.load(path2)['oof_probs_l2_true'] if path2.exists() else obj.oof_probs_l2))
    a = d[(d.id>=713)&d.Label.notna()]
    y = a.Label.to_numpy(int)
    r = s._run_pool_nested_cv(win['pool'],models,loaded,stage2_set=set(opt['stage2_model_names']),
        stage2_cap=.35,y_ge=y,ids_ge=a.id.values,fzm_ge=a.is_non_paper_header.to_numpy(bool),
        venues_ge=a.venue.to_numpy(object),years_ge=a.year.values,venues_te=d.venue.values[TEST],
        years_te=d.year.values[TEST],strata_ge=np.array([f'{v}_{int(t>1)}' for v,t in zip(a.venue,y)],object),
        opt_cfg=opt,seed=42)['cells'][win['strategy']]
    p = r['_oof_probs']
    print(r['l1_at_k1'])
    assert abs(roc_auc_score(y>1,1-p[:,0])-win['l1_at_k1']['binary_auc'])<1e-5
    np.savez(path,oof=p,test=r['_test_probs'],ids=a.id.values)
    return p

def audit():
    OUT.mkdir(exist_ok=True,parents=True)
    d = records()
    profiles = pd.read_parquet(EXT/'author_profiles.parquet')
    p21 = recover(d)
    s18 = np.load('artifacts/session18_dm/oof_and_test_predictions.npz')
    a = d[(d.id>=713)&d.Label.notna()].copy()
    assert np.array_equal(a.id,s18['ids_ge'])
    a['p18'] = 1-s18['nested_oof_probs_cal'][:,0]
    a['p21'] = 1-p21[:,0]
    a['worth'] = (a.p18+a.p21)/2
    a['title_words'] = a.title.str.split().str.len()
    a['colon'] = a.title.str.contains(':').astype(float)
    fields = ['page_count','title_words','colon','ref_count','max_auth_h_index','mean_auth_ai_ml_share',
              'cited_ai_ml_venue_ratio','cited_verif_fm_ratio','n_institutions','has_arxiv','has_official_toc']
    out = {'profiles':len(profiles),'definition':'Mean S18/S21 OOF worth. Within-class comparison to other papers in scope.'}
    for scope in ['global','lics_main','cav_main']:
        b = a if scope=='global' else a[a.sub_venue_cat==scope]
        for role,t in [('FP',b[b.Label==1]),('FN',b[b.Label>=4])]:
            x = t.sort_values('worth',ascending=role=='FN').head(60)
            rest = t.drop(x.index)
            vocab = CountVectorizer(stop_words='english',min_df=3,binary=True)
            mat = vocab.fit_transform(t.title)
            mask = t.index.isin(x.index)
            freq = np.asarray(mat[mask].sum(0)).ravel()
            score = (freq+1)/(len(x)+2)-(np.asarray(mat[~mask].sum(0)).ravel()+1)/(len(rest)+2)
            terms = {vocab.get_feature_names_out()[i]:int(freq[i]) for i in (-score).argsort()[:10]}
            values = {f:[round(float(z[f].mean()),4) if z[f].notna().any() else None for z in (x,rest)] for f in fields}
            out[scope+'_'+role] = dict(n=len(x),comparison_n=len(rest),terms=terms,means=values,
                tracks=x.official_section_name.value_counts().head().to_dict(),
                rows=x[['id','title','Label','p18','p21','worth','official_section_name','arxiv_primary_cat']].to_dict('records'))
            print(scope,role,len(rest),terms,values,*x.title.iloc[:3])
    (OUT/'wp1_error_discovery.json').write_text(json.dumps(out,indent=2,default=str),encoding='utf8')

if __name__=='__main__':
    audit()
