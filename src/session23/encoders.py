"""Local top-block fine tuning on rich_v4_s23. No remote code or hub requests."""
import json
import time
from copy import deepcopy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from .data import OUT, TEST, device, clear, load, records, splits, cards

NAMES = dict(ce='ft_binary_focal_ce_bgem3_s23',specter='ft_specter2_dualhead_richv4_s23',
             arctic='ft_arctic_dualhead_richv4_s23',e5='ft_e5_dualhead_richv4_s23')

def persona(d,tr):
    """Use train-only words and a within-venue hard negative closest to positives."""
    v = d.venue.values
    labels = d.Label.values
    result = {}
    for venue in np.unique(v):
        a = tr[v[tr]==venue]
        if len(a)<30: a = tr
        vec = TfidfVectorizer(stop_words='english',min_df=2,ngram_range=(1,2))
        x = vec.fit_transform(d.clean_title.iloc[a])
        pos,neg = labels[a]>=4,labels[a]==1
        query = 'Recommend a paper about formal reasoning, planning, rules or verified learning.'
        if pos.any() and neg.any():
            mean = np.asarray(x[pos].mean(0)).ravel()
            contrast = mean-np.asarray(x[neg].mean(0)).ravel()
            hard = a[neg][np.argmax(x[neg]@mean)]
            query += ' Focus on '+', '.join(vec.get_feature_names_out()[contrast.argsort()[-9:]])+'.'
            query += ' Despite related terms, avoid work like '+d.clean_title.iloc[hard][:165]
        result[venue] = query
    return [result[k] for k in v]

def cache_layers(name,d,tr,dev):
    tok,net = load(name,dev)
    seqs = list(cards(d))
    if name=='ce':
        batch = tok(persona(d,tr),seqs,truncation='only_second',max_length=768)
    else:
        batch = tok(seqs,truncation=True,max_length=512)
    # Cache contextual vectors after all but two blocks. Keep the prefix
    # verbatim and pool successive spans of the remaining contextual tokens.
    tail = net.encoder.layer[-2:]
    net.encoder.layer = net.encoder.layer[:-2]
    order = np.argsort(list(map(len,batch['input_ids'])))
    size = 80
    states = torch.empty((len(d),size,net.config.hidden_size),dtype=net.dtype)
    with torch.no_grad():
        for j in range(0,len(order),12):
            ix = order[j:j+12]
            b = tok.pad([{k:v[i] for k,v in batch.items()} for i in ix],return_tensors='pt').to(dev)
            h = net(**b).last_hidden_state
            if h.shape[1]>size:
                a = 48 if name=='ce' else 32
                h = torch.cat([h[:,:a],F.adaptive_avg_pool1d(h[:,a:].float().transpose(1,2),size-a).transpose(1,2).to(h.dtype)],1)
            states[ix] = F.pad(h,(0,0,0,size-h.shape[1])).cpu()
    return tail.cpu().float(),states

class Tune(nn.Module):
    def __init__(self,tail,width):
        super().__init__()
        self.layers = deepcopy(tail)
        self.head = nn.Sequential(nn.LayerNorm(width*2),nn.Dropout(.22),nn.Linear(width*2,9))
    def forward(self,x):
        for layer in self.layers:
            x = layer(x)
        z = torch.cat([x[:,0],x.mean(1)],dim=1)
        if not self.training: return self.head(z).float()
        return torch.stack([self.head(z) for _ in range(4)]).mean(0).float()

def margin(pred,y):
    mask = y[:,None]>y[None,:]
    diff = pred[:,None]-pred[None,:]
    return (F.softplus(.35-diff)*mask).sum()/mask.sum().clamp_min(1)

def loss(z,y,w,ce):
    b = (y>1).float()
    logit = z[:,0]
    binary = F.binary_cross_entropy_with_logits(logit,b,reduction='none')
    ordinal = F.binary_cross_entropy_with_logits(z[:,2:5],(y[:,None]>y.new_tensor([2,3,4])).float(),reduction='none').mean(1)
    multi = F.cross_entropy(z[:,5:],(y-2).clamp_min(0),reduction='none')
    gain = .25+.75*z[:,1].sigmoid()
    hub = F.smooth_l1_loss(gain,(y-1)/4,beta=.15,reduction='none')
    def avg(x,wt=w): return (x*wt).sum()/wt.sum().clamp_min(1)
    if ce:
        a = .55*avg(binary*(1-torch.exp(-binary))**1.5)+.30*margin(logit,b)+.15*avg(ordinal)
        return a
    return (.52*avg(binary)+.18*margin(logit,b)+.14*avg(hub+multi*.25,w*b)
            +.10*margin(z[b.bool(),1],y[b.bool()])+.06*avg(ordinal,w*b))

def train(name,cache,d,tr,q,seed,dev,epochs=4):
    torch.manual_seed(seed)
    rnd = np.random.default_rng(seed)
    layers,states = cache
    net = Tune(layers,states.shape[2]).to(dev)
    opt = torch.optim.AdamW([{'params':layer.parameters(),'lr':lr} for layer,lr in
        zip([*net.layers,net.head],[2.4e-5,4.e-5,6.e-4])],weight_decay=.015,fused=dev.type=='cuda')
    batch = 32
    steps = epochs*((len(tr)+batch-1)//batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt,[g['lr'] for g in opt.param_groups],total_steps=steps,
                                               pct_start=.12,anneal_strategy='cos')
    labels = torch.tensor(d.Label.fillna(0).to_numpy(int),device=dev,dtype=torch.long)
    w = torch.tensor(np.where(d.id<713,.5,1),device=dev,dtype=torch.float32)
    swa = torch.optim.swa_utils.AveragedModel(net,device='cpu')
    def pred(ix):
        with torch.autocast(device_type=dev.type,dtype=torch.bfloat16,enabled=states.dtype==torch.bfloat16):
            return net(states[ix].to(dev))
    for epoch in range(epochs):
        net.train()
        indices = rnd.permutation(tr)
        for j in range(0,len(tr),batch):
            ix = indices[j:j+batch]
            opt.zero_grad(set_to_none=True)
            z = pred(ix)
            objective = loss(z,labels[ix],w[ix],name=='ce')
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            sched.step()
        if epoch>=epochs-2:
            swa.update_parameters(net)
    net.load_state_dict(swa.module.state_dict())
    net.eval()
    with torch.no_grad():
        z = torch.cat([pred(q[i:i+48]) for i in range(0,len(q),48)])
        p = z[:,0].sigmoid()
        if name=='ce':
            ordinal = torch.cummin(z[:,2:5].sigmoid()/p[:,None].clamp_min(.05),dim=1).values.clamp(.01,.99)
            c = -torch.diff(F.pad(ordinal,(1,0),value=1.).contiguous(),dim=1,append=torch.zeros_like(p[:,None]))
            g = c@p.new_tensor([.25,.5,.75,1])
        else:
            c = z[:,5:].softmax(1)
            g = .25+.75*z[:,1].sigmoid()
        ans = torch.cat([p[:,None],g[:,None],(1-p)[:,None],c*p[:,None]],dim=1).cpu().numpy()
    assert np.isfinite(ans).all()
    return ans

def trial(name,d,dev,fold,cache=None):
    start = time.monotonic()
    key,tr,va = fold
    path = OUT/f'{name}_{key}_42.npz'
    if path.exists():
        z = np.load(path)
        return float(z['auc']),float(z['seconds'])
    if cache is None:
        cache = cache_layers(name,d,tr,dev)
        clear()
    pred = train(name,cache,d,tr,np.r_[va,TEST],42,dev)
    auc = roc_auc_score(d.Label.values[va]>1,pred[:len(va),0])
    elapsed = time.monotonic()-start
    np.savez(path,pred=pred,va=va,seconds=elapsed,auc=auc)
    print(name,key,42,auc,elapsed,flush=True)
    return auc,elapsed

def run(cpu=False):
    d = records()
    dev = device(cpu)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    folds = list(splits())
    guards = {}
    for name in ['specter','e5','arctic','ce']:
        guards[name] = trial(name,d,dev,folds[0])
        clear()
        (OUT/'guards.json').write_text(json.dumps(guards,indent=2))
    winner = max(['e5','arctic'],key=lambda k:guards[k][0])
    for name in ['specter',winner,'ce']:
        if guards[name][0]<.785:
            print('guard stopped',name)
            continue
        cache = None
        for key,tr,va in folds:
            seeds = [42,1042,2042] if name=='specter' else [42,1042]
            if all((OUT/f'{name}_{key}_{s}.npz').exists() for s in seeds): continue
            if cache is None:
                cache = cache_layers(name,d,tr,dev)
                clear()
            trial(name,d,dev,(key,tr,va),cache)
            for seed in seeds[1:]:
                path = OUT/f'{name}_{key}_{seed}.npz'
                if path.exists(): continue
                start = time.monotonic()
                pred = train(name,cache,d,tr,np.r_[va,TEST],seed,dev)
                auc = roc_auc_score(d.Label.values[va]>1,pred[:len(va),0])
                elapsed = time.monotonic()-start
                np.savez(path,pred=pred,va=va,seconds=elapsed,auc=auc)
                print(name,key,seed,auc,elapsed,flush=True)
            if name=='ce': cache = None
            clear()
        del cache
        clear()

if __name__=='__main__':
    run()
