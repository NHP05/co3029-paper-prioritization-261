"""Supplementary contrastive objective on full sparse and dense feature spans."""
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import expit,softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from .data import OUT,TEST,entities,frozen,records,splits,seq
from .train import ROOT
from .learners import pack

def gram(d):
    # Use exact inner products. Discard only terms whose document frequencies
    # make them uninformative in this corpus.
    names,oa = entities(d)
    title = d.clean_title
    abs_text = d.abstract.fillna('')+' '+d.recovered_abstract_v3.fillna('')
    citation = d.cited_titles_concat.fillna('')+' '+d.cited_venues_top5.fillna('')
    topics = d.topics_json.fillna('')+' '+d.paper_keywords.fillna('')+' '+d.author_career_topics_summary.fillna('')
    authors = [' '.join([s.replace(' ','_') for s in row]+ids) for row,ids in zip(names,oa)]
    graph = d.institution_oa_ids_json.fillna('')+' '+d.canonical_refs_json.fillna('')+' '+d.top_concepts_json.fillna('').str.replace(r'[^A-Z0-9 ]',' ',regex=True)
    tag = d.venue+' '+d.sub_venue_cat+' '+d.arxiv_primary_cat.fillna('')+' '+d.official_section_name.fillna('')
    n = len(d)
    text = np.zeros((n,n),'f')
    for col,w,kind in [(title,2.,'word'),(title,1.4,'char_wb'),(abs_text,1.6,'word'),
                       (citation,.75,'word'),(topics,.75,'word'),(tag,.25,'word'),(authors,.45,'word'),
                       (graph,.4,'word'),(d.oa_intro_snippet.fillna(''),.5,'word')]:
        X = TfidfVectorizer(min_df=2,max_df=.22,dtype=np.float32,ngram_range=(1,2) if kind=='word' else (3,5),
                            strip_accents='unicode',analyzer=kind,sublinear_tf=True).fit_transform(col)
        text += w*(X@X.T).toarray()
    print('sparse complete',flush=True)
    text /= 8.1
    dense = np.zeros_like(text)
    for key,x in frozen(d):
        z = normalize(x-x.mean(0))
        dense += (z@z.T)/9
    venue = d.venue.to_numpy(str)
    local = (venue[:,None]==venue[None,:])
    K = .56*text+.44*dense
    K *= 1+.30*local
    return (K+.07*local+.2).astype('f')

def fit(kernel,y,w,tr,q,seed):
    import torch
    import torch.nn.functional as F
    rng = np.random.default_rng(seed)
    a = kernel[np.ix_(tr,tr)]
    L = cholesky(a+np.eye(len(a),dtype='f')*.0005,lower=True)
    T = solve_triangular(L,kernel[np.ix_(q,tr)].T,lower=True).T
    z = torch.tensor(L)
    w = torch.tensor(w,dtype=torch.float32)
    target = torch.tensor(y[tr],dtype=torch.long)
    pos = target>1
    gt = target[:,None]>torch.arange(1,5)
    g = (target-1)/4
    weights = torch.zeros((len(a),10),requires_grad=True)
    opt = torch.optim.Adam([weights],lr=.048)
    saved = []
    for i in range(90):
        logits = z@weights
        p = logits[:,0]
        bce = F.binary_cross_entropy_with_logits(p,pos.float(),reduction='none')
        # Smooth hard-negative reweighting, with BCE retained as anchor.
        focal = bce*(1-torch.exp(-bce))**1.5
        left,right = rng.integers(len(a),size=(2,6000))
        diff = target[left]-target[right]
        pairs = pos[left]&~pos[right]
        margin = F.softplus(.6-p[left]+p[right])
        pair = (margin[pairs]*w[left[pairs]]*w[right[pairs]]).mean()
        positive = (diff>0)&pos[right]
        u = logits[:,1]
        cond = F.smooth_l1_loss(.25+.75*u.sigmoid(),g,beta=.15,reduction='none')
        rank = F.softplus(.3-u[left]+u[right])[positive].mean()
        ordinal = F.binary_cross_entropy_with_logits(logits[:,2:5],gt[:,1:].float(),reduction='none').mean(1)
        ce = F.cross_entropy(logits[:,5:],target-1,reduction='none')
        loss = (.43*bce+.20*focal+ce+pos*(cond+.5*ordinal))@w/w.sum()+.23*pair+.09*rank
        opt.zero_grad()
        (loss+.00025*weights.square().sum()).backward()
        opt.step()
        if i in (54,74,89): saved.append(weights.detach().clone())
    raw = T@torch.stack(saved).mean(0).numpy()
    g = .25+.75*(.6*expit(raw[:,1])+.4*expit(raw[:,2:5]).mean(1))
    return pack(expit(raw[:,0]),g,softmax(raw[:,5:],axis=1))

def run():
    import torch
    torch.set_num_threads(1)
    d = records()
    y = d.Label.fillna(0).to_numpy(int)
    w = np.where(d.id<713,.5,1.)
    ROOT.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(1):
        K = gram(d)
        def job(fold):
            name,tr,va = fold
            file = ROOT/f'{name}_contrast_1.npz'
            if file.exists(): return
            start = time.monotonic()
            part = np.load(OUT/f'dm_v23_{name}.npz')['part'][tr]
            inner = np.zeros((len(tr),7))
            for j in range(5):
                mask = part==j
                inner[mask] = fit(K,y,w[tr[~mask]],tr[~mask],tr[mask],42+j)
            q = np.r_[va,TEST]
            pred = fit(K,y,w[tr],tr,q,42)
            perturbed = y.copy()
            perturbed[va] = 1+y[va]%5
            delta = np.max(np.abs(pred-fit(K,perturbed,w[tr],tr,q,42)))
            assert delta==0
            np.savez(file,inner=inner,pred=pred,va=va,tr=tr,seconds=time.monotonic()-start,delta=delta)
            from sklearn.metrics import roc_auc_score
            print(name,roc_auc_score(y[va]>1,pred[:len(va),0]),flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(job,splits()))

if __name__=='__main__':
    run()
