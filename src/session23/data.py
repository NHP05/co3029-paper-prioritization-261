"""ID-checked metadata, author components and frozen views, entirely local."""
import html
import json
import re
import gc
from pathlib import Path
import numpy as np
from sklearn.preprocessing import normalize
from .discovery import OUT, EXT, N, TEST, CLEAN, records

MODELS = dict(m3='BAAI/bge-m3', arctic='Snowflake/snowflake-arctic-embed-l-v2.0',
              ce='BAAI/bge-reranker-v2-m3', specter='allenai/specter2_base', e5='intfloat/e5-large-v2')
SPLIT = OUT/'splits_10fold_v23.npz'

def clean(x):
    s = html.unescape(html.unescape(str(x)))
    return re.sub(r'\s+', ' ', re.sub(r'\s*,\s*', ', ', s)).strip(' ,') if s not in ('nan','None','<NA>') else ''

def seq(s):
    return json.loads(s) if isinstance(s,str) and s.startswith('[') else []

def cards(d):
    for a in d.itertuples():
        fields = [a.title, f'{a.venue} ({a.year})', a.official_section_name, f'{a.page_count} pages' if a.page_count>0 else '',
                  a.arxiv_primary_cat, a.authors, ', '.join(seq(a.institutions_json)), ', '.join(seq(a.topics_json)),
                  a.paper_keywords, clean(a.abstract) or a.recovered_abstract_v3, a.cited_titles_concat, a.oa_intro_snippet]
        yield ' | '.join(filter(None,map(clean,fields)))

def entities(d):
    def load(file,key):
        with (EXT/'v3_cache'/file).open(encoding='utf8') as stream:
            return {r[key]:r for r in map(json.loads,stream)}
    works = load('oa_works_meta.jsonl','oa_id')
    authors = load('s2_works_rich.jsonl','key')
    names,ids = [],[]
    for row in d.itertuples():
        canon = list(row.canonical_authors) or seq(row.recovered_authors_json)
        names.append(canon)
        oa = works.get(str(row.openalex_id).split('/')[-1],{}).get('author_oa_ids') or []
        s2 = authors.get(f'{row.split}:{row.row_idx}',{}).get('s2_authors') or []
        ids.append(['OA:'+str(x).split('/')[-1] for x in oa if x] or
                   ['S2:'+str(x['author_id']) for x in s2 if x.get('author_id')] or ['CANON:'+x for x in canon])
    return names,ids

def splits():
    with np.load(SPLIT) as z:
        for prefix,n in [('f10',10),('l2t',5)]:
            for i in range(n):
                yield prefix+str(i),z[f'{prefix}_tr_{i}'],z[f'{prefix}_va_{i}']

def prepare(d):
    from src.features.s20_clean10f_pipeline import build_clean_10fold_splits
    from src.optimization.cv_splitter import build_true_author_group_splits
    tr = d.iloc[:N].copy()
    tr.Label = tr.Label.astype(int)
    _,oa = entities(d)
    l2,stats = build_true_author_group_splits(tr,oa[:N])
    payload = dict(train_ids=tr.id.values,test_ids=d.id.values[TEST],ge713_idx=np.flatnonzero(tr.id>=713))
    for prefix,folds in [('f10',build_clean_10fold_splits(tr)),('l2t',l2)]:
        assert np.array_equal(np.sort(np.concatenate([s.val_idx for s in folds])),payload['ge713_idx'])
        for i,s in enumerate(folds):
            a,b = s.train_idx,s.val_idx
            assert not set(tr.duplicate_group.values[a]).intersection(tr.duplicate_group.values[b])
            if prefix=='l2t':
                assert not {k for j in a for k in oa[j]}.intersection(k for j in b for k in oa[j])
            payload[f'{prefix}_tr_{i}'],payload[f'{prefix}_va_{i}'] = a,b
    old = np.load(CLEAN/'splits_10fold.npz')
    print(stats, 'mismatches', [k for k,v in payload.items() if not np.array_equal(old[k],v)])
    np.savez(SPLIT,**payload)
    (OUT/'rich_v4_s23.json').write_text(json.dumps(list(cards(d)),ensure_ascii=False), encoding='utf8')

def device(cpu=False):
    import torch
    return torch.device('cuda' if not cpu and torch.cuda.is_available() else 'cpu')

def clear():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def load(name,dev):
    import torch
    from transformers import AutoTokenizer,AutoModel
    path = MODELS[name]
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    dtype = torch.bfloat16 if dev.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float32
    net = AutoModel.from_pretrained(path,local_files_only=True,dtype=dtype).to(dev).eval()
    count = sum(p.numel() for p in net.parameters())
    print(name,count,dev,dtype)
    assert count <= 568_000_000
    return tok,net

def extract(name,text,dev):
    import torch
    tok,net = load(name,dev)
    data = tok(text,truncation=True,max_length=768,padding=False)
    out = np.empty((len(text),1024),np.float32)
    order = np.argsort(list(map(len,data['input_ids'])))
    with torch.inference_mode():
        for j in range(0,len(text),12):
            ix = order[j:j+12]
            x = tok.pad([{k:v[i] for k,v in data.items()} for i in ix],return_tensors='pt').to(dev)
            out[ix] = net(**x).last_hidden_state[:,0].float().cpu().numpy()
            if j%600==0: print(name,j)
    assert np.isfinite(out).all()
    return normalize(out)

def frozen(d):
    paths = sorted(Path('artifacts/session5/embeddings').glob('*__view_?.npz'))
    paths.append(Path('artifacts/session17_dm/embeddings/bge_large__v4_reftitles_concepts.npz'))
    assert len(paths)==7
    for file in paths:
        z = np.load(file)
        assert np.array_equal(d.id,np.r_[z['train_ids'],z['test_ids']])
        yield file.stem,normalize(np.vstack([z['X_train'],z['X_test']]).astype('f'))
    for name in ['m3','arctic']:
        z = np.load(OUT/f'{name}.npz')
        assert np.array_equal(d.id,z['ids'])
        yield name,z['X']

def run(cpu=False):
    d = records()
    prepare(d)
    for name in ['m3','arctic']:
        path = OUT/f'{name}.npz'
        if not path.exists():
            x = extract(name,list(cards(d)),device(cpu))
            np.savez(path,X=x,ids=d.id.values)
            clear()
    print([(k,v.shape) for k,v in frozen(d)])

if __name__=='__main__':
    run()
