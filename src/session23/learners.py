"""Two-head learners. Column order is worth, conditional gain, then five classes."""
import os
import numpy as np
from scipy.special import expit,softmax
from scipy.linalg import solve
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

def _worker_threads(cap=2):
    return max(1, min(os.cpu_count() or 1, int(cap)))

def pack(p,g,c):
    return np.c_[np.clip(p,.001,.999),np.clip(g,.251,.999),c]

def groups(n):
    return [298]*(n//298)+([n%298] if n%298 else [])

def standard(x):
    return (x-x.mean())/max(1.e-5,x.std())

def score_to_gain(scores,y):
    return y.mean()+standard(scores)*.105

def light(X,y,w,T,seed):
    import lightgbm as lgb
    n_thr = _worker_threads(2)
    kw = dict(num_leaves=13,max_depth=5,learning_rate=.06,feature_fraction=.42,
              bagging_freq=1,bagging_fraction=.84,lambda_l2=6,verbosity=-1,
              num_threads=n_thr,seed=seed,force_col_wise=True,max_bin=63)
    def fit(rows,target,obj,steps,rank=False,**extra):
        data = lgb.Dataset(X[rows],label=target,weight=w[rows],group=groups(len(target)) if rank else None)
        model = lgb.train(dict(**kw,objective=obj,**extra),data,num_boost_round=steps)
        return model.predict(T,num_threads=n_thr)
    pos = y>1
    allrows = np.ones(len(y),bool)
    p = fit(allrows,pos.astype(int),'binary',96,is_unbalance=False)
    g = (y[pos]-1)/4
    h = fit(pos,g,'huber',70,alpha=.25)
    r = fit(pos,y[pos]-2,'lambdarank',56,True,lambdarank_truncation_level=298,label_gain=[0,1,2,3])
    c = fit(allrows,y-1,'multiclass',62,num_class=5)
    return pack(p,.6*h+.4*score_to_gain(r,g),c)

def hist(X,y,w,T,seed):
    import xgboost as xgb
    n_thr = _worker_threads(2)
    kw = dict(max_depth=4,eta=.07,subsample=.83,colsample_bytree=.38,reg_lambda=8,
              nthread=n_thr,tree_method='hist',max_bin=48,seed=seed)
    test = xgb.DMatrix(T,nthread=n_thr)
    def fit(rows,labels,obj,steps,**extra):
        rank = obj.startswith('rank')
        data = xgb.DMatrix(X[rows],label=labels,nthread=n_thr,weight=None if rank else w[rows])
        if rank: data.set_group(groups(len(labels)))
        return xgb.train(dict(**kw,objective=obj,**extra),data,num_boost_round=steps).predict(test)
    a = np.ones(len(y),bool)
    b = y>1
    p = fit(a,b,'binary:logistic',82)
    p = .8*p+.2*expit(standard(fit(a,b,'rank:pairwise',45))*1.45+np.log(b.mean()/(1-b.mean())))
    g = (y[b]-1)/4
    h = fit(b,g,'reg:squarederror',65)
    r = fit(b,y[b]-2,'rank:pairwise',45)
    c = fit(a,y-1,'multi:softprob',60,num_class=5)
    return pack(p,.65*h+.35*score_to_gain(r,g),c)

def cat(X,y,w,T,seed,cat_data):
    from catboost import CatBoostClassifier,CatBoostRegressor,CatBoostRanker,Pool
    c_thr = _worker_threads(1)
    kw = dict(iterations=60,depth=4,learning_rate=.125,l2_leaf_reg=7,rsm=.28,max_ctr_complexity=1,thread_count=c_thr,
              allow_writing_files=False,verbose=False,random_seed=seed,border_count=40)
    # Integer codes passed as categoricals. CatBoost computes ordered stats.
    a,b = cat_data
    def combine(x,z):
        import pandas as pd
        df = pd.DataFrame(x)
        for j,v in enumerate(z.T): df['cat'+str(j)] = v.astype(int)
        return df
    tr,te = combine(X,a),combine(T,b)
    cats = list(range(X.shape[1],tr.shape[1]))
    test = Pool(te,cat_features=cats,thread_count=c_thr)
    def learn(model,m,t,rank=False):
        data = Pool(tr.iloc[m],t,weight=None if rank else w[m],cat_features=cats,thread_count=c_thr,
                    group_id=np.arange(len(t))//298 if rank else None)
        model.fit(data)
        return (model.predict_proba(test,thread_count=c_thr) if isinstance(model,CatBoostClassifier)
                else model.predict(test,thread_count=c_thr))
    allrows = np.ones(len(y),bool)
    pos = y>1
    p = learn(CatBoostClassifier(**kw),allrows,pos.astype(int))[:,1]
    c = learn(CatBoostClassifier(**kw),allrows,y-1)
    g = (y[pos]-1)/4
    h = learn(CatBoostRegressor(**kw),pos,g)
    r = learn(CatBoostRanker(loss_function='YetiRank',**{**kw,'iterations':20}),pos,g,True)
    return pack(p,.72*h+.28*score_to_gain(r,g),c)

def kernel(X,y,w,T,gram):
    # The stored Gram matrix uses all full-dimensional normalized embeddings,
    # sparse multi-field TF-IDF and graph rows. Add a compact tabular kernel.
    from sklearn.preprocessing import normalize
    scaler = StandardScaler().fit(X)
    x,t = [normalize(scaler.transform(z).clip(-4,4)) for z in (X,T)]
    k,s = gram[0]+.22*x@x.T,gram[1]+.22*t@x.T
    k = k.astype('d')
    s = s.astype('d')
    # Cholesky coordinates are an exact isometry on the training span.
    from scipy.linalg import cholesky,solve_triangular
    L = cholesky(k+np.eye(len(k))*1e-5,lower=True)
    V = solve_triangular(L,s.T,lower=True).T
    def lr(target):
        return LogisticRegression(C=5,max_iter=160).fit(L,target,sample_weight=w).predict_proba(V)
    b = y>1
    p,c = lr(b)[:,1],lr(y)
    g = (y[b]-1)/4
    a = k[b][:,b]
    ridge = solve(a+np.diag(3/w[b]),g-g.mean(),assume_a='pos')
    h = s[:,b]@ridge+g.mean()
    diag = np.diag(a)
    rbf = np.exp(-.45*(diag[:,None]+diag-2*a))
    ts = np.exp(-.45*(diag[None,:]+np.median(diag)-2*s[:,b]))
    r = SVR(kernel='precomputed',C=.45,epsilon=.115).fit(rbf,g,sample_weight=w[b]).predict(ts)
    return pack(p,.75*h+.25*r,c)

def tabicl(X,y,T,seed,dev,n_est):
    from tabicl import TabICLClassifier,TabICLRegressor
    from pathlib import Path
    from huggingface_hub.constants import HF_HUB_CACHE
    from .data import clear
    b = y>1
    def fit(clf,x,z,seed):
        kind = 'classifier' if clf else 'regressor'
        path = next(Path(HF_HUB_CACHE).glob(f'models--jingang--TabICL/snapshots/*/tabicl-{kind}-v2-20260212.ckpt'))
        model = (TabICLClassifier if clf else TabICLRegressor)(model_path=path,allow_auto_download=False,
                  n_estimators=n_est,device=dev,random_state=seed,batch_size=4,n_jobs=_worker_threads(2),verbose=False)
        model.fit(x,z)
        return model.predict_proba(T) if clf else model.predict(T)
    p = fit(True,X,b.astype(int),seed)[:,1]
    c = fit(True,X,y-1,seed+100)
    h = fit(False,X[b],(y[b]-1)/4,seed+200)
    clear()
    return pack(p,h,c)

def neural(X,y,w,T,seed,dev):
    import torch
    from torch import nn
    import torch.nn.functional as F
    torch.manual_seed(seed)
    scale = StandardScaler().fit(X)
    def tensor(z):
        return torch.as_tensor(z,device=dev,dtype=torch.float32)
    x,t = [tensor(scale.transform(z).clip(-4,4)) for z in (X,T)]
    labels,weight = tensor(y),tensor(w)
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Dropout(.14),nn.Linear(x.shape[1],96),nn.LayerNorm(96),nn.SiLU())
            self.gate = nn.Sequential(nn.Linear(96,192),nn.GLU(),nn.Dropout(.28),nn.Linear(96,96))
            self.head = nn.Sequential(nn.LayerNorm(96),nn.Dropout(.25),nn.Linear(96,7))
        def forward(self,X):
            h = self.stem(X)
            return self.head(h+self.gate(h))
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.08)
    rng = np.random.default_rng(seed)
    strata = [np.where(y==i)[0] for i in range(1,6)]
    for epoch in range(12):
        # Stratified resampling with randomized boundaries, exactly 298 rows.
        batches = int(np.ceil(len(y)/298))
        for _ in range(batches):
            sizes = rng.multinomial(298,[len(a)/len(y) for a in strata])
            ix = np.concatenate([rng.choice(a,n) for a,n in zip(strata,sizes)])
            z = net(x[ix])
            a = labels[ix]
            b = (a>1).float()
            p,g = z[:,0].sigmoid(),.25+.75*z[:,1].sigmoid()
            true = (a-1)/4
            mu = p*g
            keep = torch.sigmoid((mu+.628*p-.56)/.075)
            rank = 1+(torch.sigmoid((mu[None,:]-mu[:,None])/.05)*keep[None,:]).sum(1)
            discount = keep/torch.log2(1+rank)
            Q = (discount*true).sum()/discount.sum().clamp_min(.001)
            R = (keep*b).sum()/b.sum().clamp_min(1)
            loss = F.binary_cross_entropy_with_logits(z[:,0],b,reduction='none')
            huber = F.smooth_l1_loss(g,true,reduction='none',beta=.1)
            pair = ((a[:,None]>a[None,:])&(b[None,:]>0)).float()
            rank_loss = (pair*F.softplus(z[None,:,1]-z[:,None,1])).sum()/pair.sum().clamp_min(1)
            ce = F.cross_entropy(z[:,2:],a.long()-1,reduction='none')
            objective = ((loss+.35*ce+b*huber)*weight[ix]).mean()+.15*rank_loss-.85*2*Q*R/(Q+R+.0001)
            opt.zero_grad(set_to_none=True)
            objective.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        out = net(t).cpu().numpy()
    return pack(expit(out[:,0]),.25+.75*expit(out[:,1]),softmax(out[:,2:],axis=1))

