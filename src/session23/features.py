"""Session 23. All label-dependent computations take an explicit reference set.

Static text vocabularies, unlabeled itemsets, edges and similarities use visible
metadata transductively. Rule support/confidence and all projections are local.
"""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
import time
import threading
import os
import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .data import OUT, N, TEST, records, entities, seq, frozen, splits

_liblinear_lock = threading.Lock()

def incidence(tokens):
    return MultiLabelBinarizer(sparse_output=True).fit_transform(tokens).astype('f').tocsr()

def transition(mat):
    mat = mat.tocsr().astype('f')
    mat.setdiag(0)
    mat.eliminate_zeros()
    return normalize(mat,norm='l1')

def text_blocks(d):
    fields = [d.clean_title,d.abstract.fillna('')+' '+d.recovered_abstract_v3.fillna(''),
              d.oa_intro_snippet,d.official_section_name,
              d.paper_keywords.fillna('')+' '+d.topics_json.fillna(''),d.cited_titles_concat]
    out = []
    for j,field in enumerate(fields):
        for kind,rng in [('word',(1,3)),('char_wb',(3,5))]:
            vec = TfidfVectorizer(analyzer=kind,ngram_range=rng,min_df=3,sublinear_tf=True,
                max_features=22000 if kind=='word' else 12000,dtype=np.float32)
            x = vec.fit_transform(field.fillna('').str.slice(0,1400))
            out.append(x*([2,1,.55,.5,.75,.65][j]))
    return normalize(sp.hstack(out,format='csr'))

def itemsets(d,topics):
    from mlxtend.frequent_patterns import fpgrowth
    items = []
    for j,a in enumerate(d.itertuples()):
        area = ('ai' if a.mean_auth_ai_ml_share>.25 else 'theory' if a.mean_auth_theory_share>.25 else 'other')
        cite = ('ai' if a.citing_ai_ml_venue_ratio>.1 else 'fm' if a.citing_verif_fm_ratio>.1 else 'other')
        row = [f'VENUE={a.venue}',f'ARXIV_CAT={a.arxiv_primary_cat}',f'PAGE_BUCKET={a.page_bucket_cat}',
               f'AUTHOR_AREA={area}',f'CITING_VENUE_GROUP={cite}']
        if a.official_section_name: row.append('OFFICIAL_TRACK='+str(a.official_section_name))
        items.append(row+[k for k,v in topics.items() if v[j]])
    enc = MultiLabelBinarizer()
    raw = enc.fit_transform(items).astype(bool)
    table = fpgrowth(pd.DataFrame(raw),min_support=.003,max_len=3)
    rules = [sorted(r) for r in table.itemsets]
    (OUT/'car_antecedents.json').write_text(json.dumps([enc.classes_[r].tolist() for r in rules]),encoding='utf8')
    return sp.csr_matrix(np.column_stack([raw[:,r].all(1) for r in rules]),dtype='f')

def static(d):
    title = d.clean_title.str.lower()
    patterns = dict(order=r'\border|definab|higher.order', probability='probabili|quantitative|markov',
        category='categ|functor|topos|algebra|lenses', security='private|crypt|security|privacy|attack|solidity',
        synthesis='synthesi|decision|reasoning|controller', tool=r'tool|solver|prover|engine|benchmark|framework|:',
        neural='deep learning|neural|relu|dnn|machine learning|adversarial', verification='verif|robust|safety|certif',
        control='vehicle|autonom|driving|motion|control|traffic', proof='proof|calculus|type theory|linear logic',
        program='program|abstraction|inference', agent='multi.agent|answer set|nonmonotonic')
    topics = {k:title.str.contains(p).to_numpy() for k,p in patterns.items()}
    topics['neural_safety'] = topics['neural'] & topics['verification']
    topics['neural_security'] = topics['neural'] & topics['security']
    rules = itemsets(d,topics)
    meta = ['year','is_non_paper_header','page_count','has_arxiv','n_institutions','fwci','cit_norm_pctl',
        'ref_count','cited_by_count','mean_auth_ai_ml_share','mean_auth_theory_share','max_auth_h_index',
        'n_cited_titles_matched','cited_ai_ml_venue_ratio','cited_verif_fm_ratio','citing_ai_ml_venue_ratio',
        'citing_pure_theory_hw_ratio','citing_verif_fm_ratio','has_oa_intro','is_short_paper_lt8p',
        'is_arxiv_cs_ai_lg','has_official_toc','is_invited_or_tutorial_title']
    basic = {k:d[k].fillna(0).to_numpy(float) for k in meta}
    basic.update(topics)
    basic.update(words=title.str.split().str.len().values, chars=title.str.len().values,
                 colon=title.str.contains(':').values,author_count=d.canonical_authors.str.len().values)
    for c in ['venue','sub_venue_cat','oa_type_cat','arxiv_primary_cat','page_bucket_cat']:
        for v,count in d[c].value_counts().items():
            if count>20: basic[f'{c}_{v}'] = (d[c]==v).values
    return basic,rules

class Context:
    def __init__(self,d):
        self.d = d
        self.venue = d.venue.to_numpy(str)
        self.ids = d.id.to_numpy(int)
        self.dup = d.duplicate_group.to_numpy(int)
        self.basic,self.rules = static(d)
        print('rules',self.rules.shape,flush=True)
        self.tf = text_blocks(d)
        names,oa = entities(d)
        self.auth = {}
        for key,rows in [('canon',names),('oa',oa)]:
            for suffix,group in [('',rows),('_venue',[[v+'|'+k for k in r] for r,v in zip(rows,self.venue)])]:
                a = incidence(group)
                # Preserve author order even though MultiLabelBinarizer sorts columns.
                enc = MultiLabelBinarizer(sparse_output=True).fit(group)
                lookup = {k:j for j,k in enumerate(enc.classes_)}
                self.auth[key+suffix] = a,np.array([[lookup[row[0]],lookup[row[-1]]] if row else [-1,-1] for row in group])
        a = self.auth['oa'][0]
        inst = incidence([seq(s) for s in d.institution_oa_ids_json])
        refs = [seq(s) for s in d.canonical_refs_json]
        ref = incidence(refs)
        idx = {'OA:'+str(k):i for i,k in enumerate(d.openalex_id) if k}
        pairs = [(i,idx[k]) for i,r in enumerate(refs) for k in r if k in idx]
        link = sp.csr_matrix((np.ones(len(pairs)),tuple(zip(*pairs))),shape=(len(d),)*2)
        tracks = incidence([[str(v)+'/'+str(k)] if k else [] for k,v in zip(d.official_section_name,self.venue)])
        vol = d.clean_doi.str.extract(r'(10\.1007/[^_]+)_(\d+)',expand=True)
        self.basic['chapter'] = vol[1].fillna('0').to_numpy(float)*(self.venue!='lics')
        self.group = dict(track=tracks,block=incidence([[x] for x in d.dblp_subblock_id]),
                          volume=incidence([[x] if x else [] for x in vol[0].fillna('')]),
                          lab=inst,co_cite=ref,venue_year=incidence([[f'{v}_{y}'] for v,y in zip(d.venue,d.year)]))
        dist = np.abs(self.ids[:,None]-self.ids[None,:])
        near = (self.venue[:,None]==self.venue[None,:])&(self.venue[:,None]!='lics')&(dist<18)
        local = sp.csr_matrix(near*np.exp(-dist/3))
        self.layers = [transition(m) for m in (a@a.T,inst@inst.T,link+link.T,ref@ref.T,tracks@tracks.T,local)]
        self.mix = sum(self.layers)/6
        self.views = {}
        self.kernel = np.zeros((len(d),)*2,'f')
        for key,x in frozen(d):
            self.views[key] = x,x@x.T
            self.kernel += self.views[key][1]/9
        self.graph = sum(self.layers[:4]).tocsr()
        self.kernel += .45*(self.tf@self.tf.T).toarray()+.12*(self.graph@self.graph.T).toarray()
        np.save(OUT/'kernel.npy',self.kernel)
        print('views',len(self.views),self.tf.shape,'edges', [m.nnz for m in self.layers],flush=True)

def targets(y,r):
    g = (y[r]-1)/4
    p = (g>0).astype('f')
    t = np.c_[p,g,g>=.75,1-p].astype('f')
    counts = np.ones_like(t)
    counts[:,1] = p
    return t,counts,t.sum(0)/np.maximum(counts.sum(0),1)

def profile(c,r,q,y,out):
    t,n,prior = targets(y,r)
    for key,(a,end) in c.auth.items():
        counts,sums = a[r].T@n,a[r].T@t
        u = a[q]
        nz = np.flatnonzero(np.diff(u.indptr))
        start = u.indptr[nz]
        out[key+'_papers'] = u@counts[:,0]
        for m in [1,3,8]:
            vals = (sums+m*prior)/(counts+m)
            ends = np.vstack([vals,prior])[end[q]]
            avg = (u@vals)/np.maximum(np.diff(u.indptr)[:,None],1)
            hi,lo = np.tile(prior,(len(q),1)),np.tile(prior,(len(q),1))
            hi[nz] = np.maximum.reduceat(vals[u.indices],start,axis=0)
            lo[nz] = np.minimum.reduceat(vals[u.indices],start,axis=0)
            avg[np.diff(u.indptr)==0] = prior
            for label,x in [('mean',avg),('max',hi),('min',lo),('first',ends[:,0]),('last',ends[:,1])]:
                for j,h in enumerate(['p','cond','L45','L1']):
                    out[f'{key}_{m}_{label}_{h}'] = x[:,j]
    for key,a in c.group.items():
        u = a[q]
        cnt = u@(a[r].T@n)
        val = (u@(a[r].T@t)+3*prior)/(cnt+3)
        for j,h in enumerate(['p','cond','L45']):
            out[key+h] = val[:,j]*(c.venue[q]!='lics' if key in ['track','volume','block'] else 1)
    seed = np.zeros((len(y),4),'f')
    seed[r] = np.c_[t[:,:2],n[:,:2]]
    for j,m in enumerate([*c.layers,c.mix]):
        v = m@seed
        for _ in range(10 if j==6 else 1):
            v = m@(.35*seed+.65*v)
        for k in range(2):
            out[f'graph{j}_{k}'] = (v[q,k]+.035*prior[k])/(v[q,k+2]+.035)
    lag = c.ids[q,None]-c.ids[r]
    ok = (c.venue[q,None]==c.venue[r])&(c.venue[q,None]!='lics')
    for sign in [1,-1]:
        dist = np.where(ok&(lag*sign>0),np.abs(lag),10000)
        out[f'lag{sign}'] = np.where(dist.min(1)<10000,dist.min(1),0)
        out[f'neighbor{sign}'] = y[r[dist.argmin(1)]]*(dist.min(1)<10000)
    for scale in [1.,2.5,6.]:
        w = np.exp(-np.abs(lag).astype('f')/scale)*ok
        sm = (w@t+.3*prior)/(w@n+.3)
        for j in range(3): out[f'lag{scale:g}_sm{j}'] = sm[:,j]*(c.venue[q]!='lics')
    a = c.rules
    sums,counts = a[r].T@t,a[r].T@n
    rates = (sums+6*prior)/(counts+6)
    for j in range(3):
        lift = rates[:,j]/prior[j]
        active = (counts[:,j]>=8)&((lift>1.12)|(lift<.88))
        votes = a[q][:,active]
        diff = lift[active]-1
        out[f'car{j}_votes'] = votes@diff/np.maximum(1,np.diff(votes.indptr))
        for s in [-1,1]:
            out[f'car{j}_{s}'] = np.asarray(votes.multiply(s*diff).max(axis=1).toarray()).ravel() if active.any() else np.zeros(len(q))

def language(c,r,q,y,out):
    X = c.tf
    binary = (y>1).astype(int)
    def pred(a,b):
        v = X[a]
        z = binary[a]
        ratio = np.log((1+v.T@z)/(1+v.T@(1-z)))+np.log((1+len(z)-z.sum())/(1+z.sum()))
        weights = ratio.astype('f')
        top = np.argpartition(-np.abs(weights),18000)[:18000]
        def proj(i):
            return X[i][:,top].multiply(weights[top]).tocsr()
        train = proj(a)
        # liblinear uses process-wide random state for dual coordinate descent.
        with _liblinear_lock:
            model = LinearSVC(C=1,dual=True,max_iter=400,random_state=42).fit(train,z)
        platt = LogisticRegression(C=.15).fit(model.decision_function(train)[:,None],z)
        return platt.predict_proba(model.decision_function(proj(b))[:,None])[:,1],X[b]@weights
    glob,out['nb_logodds'] = pred(r,q)
    local = glob.copy()
    for v in np.unique(c.venue[q]):
        a = r[c.venue[r]==v]
        m = c.venue[q]==v
        if len(a)>35 and len(np.unique(binary[a]))==2:
            w = len(a)/(len(a)+240)
            local[m] += w*(pred(a,q[m])[0]-glob[m])
    out['nb_global'],out['nb_local'] = glob,local

def prototypes(sim,idx,q):
    # Kernel spherical k-means. An assignment matrix represents weighted means
    # in the original feature space. Centroids are normalized after each step.
    a = sim[np.ix_(idx,idx)]
    b = sim[np.ix_(q,idx)]
    k = min(6,len(idx))
    labels = np.random.default_rng(42).permutation(len(idx))%k
    for _ in range(8):
        w = np.eye(k,dtype='f')[labels]
        s = a@w
        norm = np.sqrt(np.maximum((s*w).sum(0),1.e-7))
        labels = (s/norm).argmax(1)
    return ((b@w)/norm).max(1)

def geometry(c,r,q,y,out):
    t,n,prior = targets(y,r)
    match = c.venue[q,None]==c.venue[r]
    pos = t[:,0]>0
    for key,(x,sim) in c.views.items():
        u = sim[np.ix_(q,r)]
        diffs = []
        for side,mask in [('skip',~pos),('strong',t[:,2]>0),('worth',pos),('weak',pos&(t[:,2]==0))]:
            group = r[mask]
            near = np.where(match[:,mask],u[:,mask],-2).max(1)
            diffs.append(np.where(near>-2,near,u[:,mask].max(1)))
            out[key+'proto_'+side] = prototypes(sim,group,q)
        out[key+'hard_margin'] = diffs[1]-diffs[0]
        out[key+'pos_margin'] = diffs[1]-diffs[3]
        # Diagonal regularized Mahalanobis distance contrast.
        inv = 1/(x[r].var(0)+.001)
        for h,mask in [('worth',pos),('gain',t[:,2]>0)]:
            other = ~pos if h=='worth' else pos&~mask
            mx,mn = x[r[mask]].mean(0),x[r[other]].mean(0)
            out[key+'mahal_'+h] = (x[q]@((mx-mn)*inv)-.5*((mx**2-mn**2)*inv).sum())
        for h,sel,target in [('worth',np.ones(len(r),bool),t[:,0]),('gain',pos,t[pos,1])]:
            a = r[sel]
            s = u[:,sel]
            top = np.argpartition(-s,39,axis=1)[:,:40]
            sort = np.take_along_axis(s,top,1).argsort(1)[:,::-1]
            nn = target[np.take_along_axis(top,sort,1)]
            for k in [5,15,40]: out[f'{key}_{h}_knn{k}'] = nn[:,:k].mean(1)
            # L2 probes in full coordinates (no projection).
            from sklearn.linear_model import Ridge
            model = Ridge(alpha=4,solver='lsqr',tol=1e-3).fit(x[a],target)
            out[key+h+'ridge'] = model.predict(x[q])
            z = target if h=='worth' else (target>=.75).astype(int)
            lr = LogisticRegression(C=3,solver='lbfgs',tol=.0002,random_state=42).fit(x[a],z)
            out[key+h+'logit'] = lr.predict_proba(x[q])[:,1]

def project(c,r,q,y):
    assert not np.intersect1d(c.dup[r],c.dup[q[q<N]]).size
    out = {k:v[q] for k,v in c.basic.items()}
    for fun in [profile,language,geometry]: fun(c,r,q,y,out)
    values = np.column_stack(list(out.values())).astype('f')
    assert np.isfinite(values).all()
    return values,list(out)

def matrix(c,name,tr,va,y,save=True):
    path = OUT/f'dm_v23_{name}.npz'
    if save and path.exists(): return
    start = time.monotonic()
    sg = StratifiedGroupKFold(5,shuffle=True,random_state=741)
    strata = [f'{c.venue[i]}_{int(y[i])}' for i in tr]
    groups = [tr[v] for _,v in sg.split(tr,strata,c.dup[tr])]
    val = np.r_[va,TEST]
    x,cols = project(c,tr,val,y)
    allx = np.zeros((len(y),len(cols)),dtype='f')
    allx[val] = x
    nested = np.zeros((5,*allx.shape),dtype='f')
    part = np.full(len(y),-1)
    for i,g in enumerate(groups):
        part[g] = i
        allx[g] = project(c,np.setdiff1d(tr,g),g,y)[0]
        nested[i,g] = allx[g]
    # Hold out BOTH the meta validation block and the rows being encoded.
    # Each pair can be reused symmetrically.
    for i,j in combinations(range(5),2):
        q = np.r_[groups[i],groups[j]]
        z,_ = project(c,np.setdiff1d(tr,q),q,y)
        nested[i,groups[j]],nested[j,groups[i]] = z[len(groups[i]):],z[:len(groups[i])]
    result = dict(x=allx,nested=nested,part=part,tr=tr,va=va,cols=cols)
    if save:
        # Run the entire procedure again with every outer validation label altered.
        altered = y.copy()
        altered[va] = 1+y[va]%5
        other = matrix(c,name,tr,va,altered,False)
        delta = max(float(np.max(np.abs(result[k]-other[k]))) for k in ['x','nested','part'])
        print(name,'perturbation',delta,flush=True)
        if delta:
            raise AssertionError((name,delta))
        np.savez(path,**result,delta=delta,seconds=time.monotonic()-start)
        print(name,'delta',delta,allx.shape,'seconds',round(time.monotonic()-start,1),flush=True)
    return result

def run():
    d = records()
    y = d.Label.fillna(0).to_numpy(int)
    with threadpool_limits(1):
        c = Context(d)
        with ThreadPoolExecutor(max_workers=int(os.getenv('S23_THREADS','5'))) as pool:
            jobs = [pool.submit(matrix,c,name,tr,va,y) for name,tr,va in splits()]
            for job in jobs: job.result()

if __name__=='__main__':
    run()
