"""Audit tables and complete paper-level differences, without test labels."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from .data import OUT,TEST,records
from .pipeline import SUMMARY,PRED,ARCH,PREV,VENUES,ranks

NAMES = {'lgbm':'LightGBM','hist':'XGBoost','cat':'CatBoost','kernel':'Full kernel','tabicl':'TabICL v2',
         'neural':'Gated MLP','contrast':'Contrastive kernel'}

def display(x):
    if x is None: return '—'
    if isinstance(x,float): return f'{x:.5f}'
    return str(x).replace('|',' / ').replace('\n',' ')

def table(columns,rows):
    def line(row): return '| '+' | '.join(map(display,row))+' |'
    return '\n'.join([line(columns),line(['---']*len(columns)),*map(line,rows)])

def recover_hedge(s16):
    """Replay just the pure-DM S16 hedge. Its archived OOF array is for the primary."""
    from src.optimization import caruana_ensemble as old
    from sklearn.metrics import roc_auc_score,log_loss
    from threadpoolctl import threadpool_limits
    path = OUT/'reference_s16h.npz'
    if path.exists():
        return np.load(path)
    cfg = 'configs/session16_dm.yaml'
    opts = old.load_session16_dm_settings(old.load_config(cfg),config_path=cfg)
    strategy = s16['hedge_strategy']
    opt = dict(opts['optimization_s16_dm'],strategies=[strategy],lpnmr_safe_routing=dict(enabled=False))
    d = Path(opts['artifacts_dir'])
    tr = pd.read_parquet(d/'train_clean.parquet').query('id>=713').reset_index(drop=True)
    te = pd.read_parquet(d/'test_clean.parquet')
    assert s16['hedge_pool_mode']=='dm_v9_pure_nonllm_full'
    members = [old.load_model_result(name,next(Path(f) for f in opts['model_search_dirs']
               if (Path(f)/(name+'.npz')).exists())) for name in s16['hedge_pool_models']]
    with threadpool_limits(1):
        result = old.evaluate_caruana_strategies_nested_cv(train_ge_df=tr,admitted_results=members,
            opt_cfg=opt,seed=42,n_trials=4,target_eval_n=298,test_df=te)
    p = result['oof_cal'][strategy]
    assert abs(roc_auc_score(tr.Label>1,1-p[:,0])-s16['nested_hedge']['binary_auc'])<1.e-6
    assert abs(log_loss(tr.Label,p)-s16['nested_hedge']['logloss_cal'])<1.e-6
    np.savez(path,ids=tr.id.values,oof=p)
    return np.load(path)

def history():
    def load(s):
        file = next(Path('artifacts').glob(f'session{s}*/ensemble_summary.json'))
        return json.loads(file.read_text(encoding='utf8'))
    s16 = load(16)
    h = s16['nested_hedge']
    out = {'S13H':[.66876,.83286,None,.62787,.60230,1.12461,None,*[None]*4],
           'S16H':[.66810,h['binary_auc'],None,h['mean_298'],h['p10_298'],h['logloss_cal'],
                   s16['layer2_true_author_hedge']['mean_298'],*[None]*4]}
    for label,s,lb in [('S21P',21,.66732),('S22',22,.66224)]:
        a = load(s)['primary_submission']
        m = a['l1_final']
        out[label] = [lb,m['binary_auc'],None,m['mean_298'],m['p10_298'],m['cal_ll'],
                      a['l2_true_final']['mean_298'],*[m['venue_aucs'][k] for k in VENUES]]
    ix = np.load(OUT/'reference_s21.npz')
    from .meta import conditional
    from scipy.stats import spearmanr
    d = records().set_index('id')
    labels = d.Label.loc[ix['ids']].values
    pos = labels>1
    out['S21P'][2] = float(spearmanr(conditional(ix['oof'])[pos],labels[pos]).statistic)
    from sklearn.metrics import roc_auc_score
    with recover_hedge(s16) as hedge:
        assert np.array_equal(hedge['ids'],ix['ids'])
        p = hedge['oof']
    venue = d.venue.loc[ix['ids']].values
    out['S16H'][2] = float(spearmanr(conditional(p)[pos],labels[pos]).statistic)
    out['S16H'][7:] = [roc_auc_score(pos[venue==k],1-p[venue==k,0]) for k in VENUES]
    return out

def write_report():
    a = json.loads(SUMMARY.read_text(encoding='utf8'))
    z = np.load(PRED)
    key = a['winner'].removeprefix('mixed_')
    data = records().set_index('id')
    err = json.loads((OUT/'wp1_error_discovery.json').read_text(encoding='utf8'))
    r = a['forensic']
    route = np.mean([v for k,v in a['route'].items() if k.startswith('f10')],axis=0)
    overlap = sum(a['legacy']['pair']['legacy_author_overlap_rows'])
    lines = ['# Session 23 · Paper recommendation audit',
        f"**{a['winner']}** kept {r['kept']} of 596 papers ({r['pct']:.2f}%). Kaggle scores are unknown. "
        f"SHA-256 \u0060{a['sha256']}\u0060.",
        '## 1. Error discovery',
        'Within each venue, the 60 highest-scoring negatives and lowest-scoring ratings 4–5 are compared with the other papers of the same label group. The score is the mean S18 and reconstructed S21 out-of-fold worth probability. These contrasts are descriptive.',
        table(['Slice','Title term','Hits / 60','Other n','Comparison','New features'],[
         [k,term,err[k]['terms'][term],err[k]['comparison_n'],feature+' '+ ' vs '.join(map(str,err[k]['means'][feature])),response]
         for k,term,feature,response in [
            ('lics_main_FP','order','max_auth_h_index','Order, definability, smoothed author and hard-negative margins'),
            ('lics_main_FN','markov','ref_count','Markov, proof and calculus indicators, full-dimensional neighbors'),
            ('cav_main_FP','learning','has_arxiv','ArXiv category, neural security vs verification, official section'),
            ('cav_main_FN','synthesis','cited_ai_ml_venue_ratio','Synthesis, tools, control and two-head citation diffusion')]]),
        'Only six high-rated LICS papers fall outside its 60-row slice. See wp1_error_discovery.json for the individual titles, global slices and full feature contrasts.',
        '## 2. Model leaderboard',
        'Metrics use 1,781 eligible train papers. Each of 1,000 seeded draws selects 596 papers, keeps the best 328 by μ + 0.628p, then scores two disjoint 298-paper halves in descending μ order. Conditional ρ uses positive papers only. The last column is the correlation of expected gain with S21. Times sum fold wall times, including overlapping jobs. Stage 2 adds nine frozen-encoder probe groups and disagreement, with no legacy features.',
    ]
    rows = []
    for k,m in a['board'].items():
        x,l = m['clean'],m['author']
        family,_,stage = k.partition('_')
        rows.append([NAMES.get(family,family)+' '+stage,x['auc'],x['cond'],x['mean'],x['p10'],l['mean'],l['auc'],
                     round(a['wall'][k]) or None,x['rho_s21']])
    lines += [table(['Model · stage','AUC','Cond ρ','Mean','P10','Author mean','Author AUC','Seconds','ρ S21'],rows)]
    lines += ['Fold 0 pilots used two trainable transformer blocks over pooled contextual states, bfloat16, a cosine schedule, multiple dropouts and averaging the last two epochs. The 0.785 cutoff stopped every pilot. There are no full-fold estimates for those encoders.',
        table(['Pilot','Fold 0 AUC','Seconds','Outcome'],[[k,v[0],round(v[1]),'Stopped'] for k,v in a['pilots'].items()]),
        'Five original encoders enter only after the strict predictions are complete. Each gets 16% and the new stack gets 20% on the logit scale. '
        f'Only two encoders have historical author predictions. Applying the current author identifiers to the old folds reveals {overlap} validation rows sharing an author with training. The mixed blend therefore has no comparable author score. Regrouped fold 0 is diagnostic only.',
        table(['Legacy encoder','Original OOF AUC','Regrouped fold 0','Original author AUC'],[
             [m['model'],m['original_auc'],m['regrouped_auc_diagnostic_only']['f100'],m['native_author_auc']] for m in a['legacy'].values()]),
        '## 3. Two heads and selection',
        'Strict folds exclude duplicates. Author validation additionally excludes connected authors. Five inner groups generate training features and excluding each pair of inner groups prevents meta-validation labels from entering inner training features. Text vocabularies, itemsets, frozen views and graph edges use visible unlabeled metadata from both splits. Only training references supply label statistics.',
        f"Maximum feature and meta label perturbations were zero. The largest reported stage-2 coefficient share was {a['stage2_max']:.4f}. Year offsets affect LPNMR alone.",
        'LightGBM stage 1 compares a weight of 0.5 for training IDs below 713 with excluding those IDs from CAV and LICS fits. The table averages inner binary log loss over the ten clean folds before blending venue specialists. Lower is better. Exclusion slightly increased loss for both venues. KR and LPNMR retain weight 0.5.',
        table(['Venue','Weight 0.5','Weight 0','Mean specialist weight'],[[v,*row] for v,row in zip(['LICS','CAV'],route)]),
        'The final ranking uses unshifted expected gain. The selection search compares gamma prefixes and fixed-point candidates, testing every size from 321 to 332. It estimates the nonlinear expectation by Monte Carlo. This is a finite search, with no global optimality guarantee. The μ-only and κ = 1.06 references choose unconstrained prefix sizes, so the gains include any effect of the size constraint.']
    rows = []
    for layer in ['clean','mixed']:
        for k in ['dual','unified']:
            v = a['ablation'][k]
            s = v[layer+'_band']
            m = a['board'][k][layer]
            rows.append([layer,k,m['auc'],m['cal_ll'],s['Q'],s['R'],s['mean'],s['p10'],
                         v[layer+'_mu_prefix']['mean'],v[layer+'_kappa']['mean'],
                         s['mean']-v[layer+'_mu_prefix']['mean'],s['mean']-v[layer+'_kappa']['mean']])
    lines += [table(['Split','Head','AUC','CalLL','Q','Recall','Mean','P10','μ only','κ','Δ μ','Δ κ'],rows),
        ' '.join(f"Dual minus unified ({layer}) {a['ablation']['dual'][layer+'_band']['mean']-a['ablation']['unified'][layer+'_band']['mean']:+.5f}." for layer in ['clean','mixed']),
        'Holding the size band constant gives the following paired comparison. The search gains very little on clean unified rows and trails both references on mixed rows. These small differences do not establish a reliable improvement.',
        table(['Split','Head','μ in band','κ in band','Search','Δ μ','Δ κ'],
              [[layer,k,mu,kap,s,s-mu,s-kap] for layer in ['clean','mixed'] for k,v in a['ablation'].items()
               for mu,kap,s in [[v[layer+'_'+mode]['mean'] for mode in ('mu_band','kappa_band','band')]]]),
        'Unified wins clean Mean and P10. Dual wins clean AUC and CalLL. To break this tie the selection score uses clean Mean + 0.50 × P10 + 0.35 × AUC − 0.50 × CalLL + 0.25 × author Mean. '
        f"Unified scores {a['ablation']['unified']['score']:.6f} and dual scores {a['ablation']['dual']['score']:.6f}. "
        'Mixed validation does not choose the head. Only candidates passing all file checks qualify. Alpha affects membership only. The simulated hidden split and ratings use common random draws across alternatives, with 24 draws per validation sample and 8,192 for the test set.',
        table(['Finalist','Alpha','Gamma','Kept','MC estimate','Guards'],[[x['key'],x['alpha'],x['decision']['gamma'],x['decision']['kept'],x['decision']['expected'],x['forensic']['passed']] for x in a['grid']]),
        '## 4. Historical progression',
        'Archived validation protocols vary. The mixed estimates pool row-level out-of-fold predictions from different splits. The historical models did not exclude each whole S23 fold, so only the strict row measures clean validation. Historical public scores are supplied project records. We reconstructed the S16 hedge from the original pure data mining pool and verified its AUC and log loss. Dashes mark unavailable metrics, including missing S13 archives and S22 conditional predictions.']
    files = {'S13H':ARCH/'session13_hedge_066876.csv','S16H':ARCH/'session16_hedge_066810.csv',
             'S21P':ARCH/'session21_primary_066732.csv','S22':PREV}
    hist = history()
    ranks_by = {}
    for label,file in files.items():
        frame = pd.read_csv(file)
        ranks_by[label] = ranks(frame.id.values,frame.priority.values)
    ranks_by['S23 mixed'] = ranks(z['test_ids'],z['priority'])
    for layer,label in [('clean','S23 strict'),('mixed','S23 mixed')]:
        v = a['ablation'][key]
        s = v[layer+'_band']
        m = a['board'][key][layer]
        hist[label] = [None,m['auc'],m['cond'],s['mean'],s['p10'],m['cal_ll'],v['author_band']['mean'] if layer=='clean' else None,
                       *[m['venue'][k] for k in VENUES]]
    for label,row in hist.items():
        rank = ranks_by.get(label)
        row.extend([f'{100*len(rank)/596:.2f}%' if rank else None])
    lines += [table(['Version','Public','AUC','Cond ρ','Mean','P10','CalLL','Author mean',*VENUES,'Kept'],[[k]+v for k,v in hist.items()]),
              'All 16 non-paper headers have priority == 0.0. Selection uses only general domain guards (zero hardcoded paper IDs).',
              '## 5. Membership and top 60']
    final = ranks_by['S23 mixed']
    def paper(i):
        return [i,data.venue.loc[i],data.title.loc[i],*[ranks_by[k].get(i) for k in ['S16H','S21P','S22','S23 mixed']]]
    columns = ['ID','Venue','Paper','S16H','S21P','S22','S23']
    from .decision import shift
    p,g = z['test_'+a['winner']][:,:2].T
    gate = shift(p,z['venue_test'],a['prior'],a['alpha'])
    utility = p*g + a['decision']['gamma']*gate
    cutoff = utility[z['priority']>0].min()
    border_ix = np.argsort(np.abs(utility - cutoff))[:10]
    lines += [f"The last included paper has utility {cutoff:.5f}. The margin is the difference from this threshold before ranking. No paper was added or removed manually.",
              table(columns+['Worth','Cond gain','Margin'],
                    [[*paper(int(z['test_ids'][j])),p[j],g[j],utility[j]-cutoff] for j in border_ix])]
    diff = {}
    for label in ['S21P','S16H']:
        base = ranks_by[label]
        added = sorted(final.keys()-base.keys(),key=final.get)
        dropped = sorted(base.keys()-final.keys(),key=base.get)
        old,new = [{i for i,j in m.items() if j<=60} for m in (base,final)]
        top = sorted(old|new,key=lambda i:(final.get(i,999),i))
        entered,exited = sorted(new-old,key=final.get),sorted(old-new,key=base.get)
        diff[label] = dict(added=added,dropped=dropped,top60_entered=entered,top60_exited=exited,
                           top60=[paper(i) for i in top])
        lines += [f'### Relative to {label} · {len(added)} added, {len(dropped)} dropped',
            f"IDs {', '.join(map(str,entered))} entered the top 60. IDs {', '.join(map(str,exited))} left the top 60.",
            table(['Change',*columns],[[k,*paper(i)] for k,ids in [('Added',added),('Dropped',dropped)] for i in ids]),
            f'### Union of the S23 and {label} top 60',table(columns,[paper(i) for i in top])]
    (OUT/'membership_s23.json').write_text(json.dumps(diff,ensure_ascii=False,indent=2),encoding='utf8')
    path = Path('reports/SESSION23.md')
    path.write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    print(path)

