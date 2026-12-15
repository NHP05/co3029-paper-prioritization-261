"""Offline full-depth encoder training. One independently verifiable file per fold."""
import os
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false')
import json, math, time, sys, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from sklearn.metrics import roc_auc_score
from src.models.deberta_encoders import build_llrd_param_groups
from src.session23.data import OUT as PREV, TEST, clear, device, records, splits, cards
from src.session23.encoders import persona, margin
from src.session23.meta import moments

ROOT = Path('artifacts/session24_last_dance')
MODELS = ROOT/'models'
NAMES = {'ce':'BAAI/bge-reranker-v2-m3','bge':'BAAI/bge-large-en-v1.5','specter':'allenai/specter2_base'}
LIMIT = 95*60

def paired(d):
    folds = list(splits())
    result = {}
    for i in range(5):
        (_,a,b),(_,c,e) = folds[2*i:2*i+2]
        t,v = np.intersect1d(a,c),np.union1d(b,e)
        assert not np.intersect1d(d.duplicate_group.values[t],d.duplicate_group.values[v]).size
        assert not np.intersect1d(t,v).size and len(v)==len(b)+len(e)
        result['pair'+str(i)] = t,v
    for key,t,v in folds[10:]:
        result[key] = t,v
    return result

def queries(d,t,v):
    q = persona(d,t)
    changed = d.copy()
    changed.loc[v,'Label'] = 1+changed.Label.values[v]%5
    assert q==persona(changed,t)
    return q

class Model(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(NAMES[name],local_files_only=True,
                    add_pooling_layer=False,dtype=torch.float32,attn_implementation='sdpa')
        self.head = nn.Sequential(nn.LayerNorm(self.encoder.config.hidden_size*2),nn.Dropout(.2),
                                  nn.Linear(self.encoder.config.hidden_size*2,7))
        self.encoder.requires_grad_(True)
    def forward(self,b):
        x = self.encoder(**b).last_hidden_state
        mask = b['attention_mask'].unsqueeze(-1)
        pool = (x*mask).sum(1)/mask.sum(1)
        z = torch.cat([x[:,0],pool],1)
        return torch.stack([self.head(z) for _ in range(5 if self.training else 1)]).float().mean(0)

def objective(z,y):
    b = (y>1).float()
    raw = F.binary_cross_entropy_with_logits(z[:,0],b,reduction='none')
    focal = (raw*(1-raw.neg().exp())**1.5).mean()
    hub = F.smooth_l1_loss(.25+.75*z[:,1].sigmoid(),(y-1)/4,beta=.15,reduction='none')
    # Ordered cumulative probabilities over four cut points.
    log = z[:,2:].log_softmax(1)
    ord_ce = torch.where(y[:,None]>torch.arange(1,5,device=y.device),
               log.flip(1).logcumsumexp(1).flip(1)[:,1:],log.logcumsumexp(1)[:,:4])
    return .50*focal+.25*margin(z[:,0],b)+.15*(hub*b).sum()/b.sum().clamp_min(1)-.10*ord_ce.mean()

def run_fold(d,txt,fold,name,key,seed,dev,bs,end):
    start=time.monotonic()
    gpu=dev.type=='cuda'
    if gpu: torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    t,v=fold
    q=np.r_[v,TEST]
    tok=AutoTokenizer.from_pretrained(NAMES[name],local_files_only=True)
    if name=='ce':
        prompt=queries(d,t,v)
        data=tok(prompt,txt,truncation='only_second',max_length=768)
    else:
        data=tok(txt,truncation=True,max_length=512)
    lengths=np.array(list(map(len,data['input_ids'])))
    items=[{k:row[i] for k,row in data.items()} for i in range(len(txt))]
    def batch(ix):
        return tok.pad([items[i] for i in ix],padding=True,pad_to_multiple_of=8,
                       return_tensors='pt').to(dev)
    net=Model(name).to(dev)
    layers=net.encoder.config.num_hidden_layers
    count=sum(p.numel() for p in net.parameters())
    assert count<=568_000_000 and all(p.requires_grad for p in net.parameters())
    lr=2.5e-5 if name=='specter' else 1.5e-5
    groups=build_llrd_param_groups(net,lr_encoder=lr,lr_head=1.5e-4,llrd_decay=.92,weight_decay=.02)
    assert set(range(layers))=={g['tier'] for g in groups if g['role'].startswith('layer_')}
    rates={g['role']:g['lr'] for g in groups}
    print(name,key,seed,'start',count,'params',layers,'blocks','batch',bs,flush=True)
    opt=torch.optim.AdamW(groups,fused=gpu)
    accum=max(1,16//bs)
    steps=4*math.ceil(len(t)/(bs*accum))
    schedule=get_cosine_schedule_with_warmup(opt,round(.10*steps),steps)
    y=torch.as_tensor(d.Label.fillna(0).to_numpy(copy=True),device=dev,dtype=torch.long)
    best=[]
    losses=[]
    def predict(ix):
        with torch.autocast(dev.type,dtype=torch.bfloat16,enabled=gpu):
            return net(batch(ix))
    for epoch in range(4):
        order=t[np.argsort(lengths[t]+rng.normal(0,30,len(t)))]
        batches=[order[j:j+bs] for j in range(0,len(order),bs)]
        rng.shuffle(batches)
        running=torch.zeros((),device=dev)
        net.train()
        for j,ix in enumerate(batches):
            if time.monotonic()>end: raise TimeoutError('WP1 budget')
            loss=objective(predict(ix),y[ix])
            running+=loss.detach()*len(ix)
            (loss/min(accum,len(batches)-(j//accum)*accum)).backward()
            if (j+1)%accum==0 or j+1==len(batches):
                if j<accum:
                    assert all(p.grad is not None for p in net.parameters())
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                schedule.step()
                opt.zero_grad(set_to_none=True)
            if epoch==0 and j in (15,127):
                print('step',j+1,'elapsed',round(time.monotonic()-start),flush=True)
        value=float(running)/len(t)
        losses.append(value)
        print(name,key,'epoch',epoch+1,'loss',round(value,5),'elapsed',round(time.monotonic()-start),flush=True)
        # Select SWA snapshots on train loss only, never on validation labels.
        if len(best)<2 or value<best[-1][0]:
            if len(best)==2: best.pop()
            best.append((value,epoch+1,{k:x.detach().cpu() for k,x in net.state_dict().items()}))
            best.sort(key=lambda x:x[0])
    del opt,schedule
    with torch.no_grad():
        for k,x in net.state_dict().items():
            if x.is_floating_point(): x.copy_(best[0][2][k].lerp_(best[1][2][k],.5))
        net.eval()
        out=torch.cat([predict(q[i:i+bs]) for i in range(0,len(q),bs)]).cpu()
    p=out[:,0].sigmoid().numpy().astype(float)
    gain=.25+.75*out[:,1].sigmoid().numpy().astype(float)
    c=moments(out[:,2:].softmax(1).numpy().astype(float),p,gain)
    pred=np.c_[p,gain,c]
    assert np.isfinite(pred).all()
    auc=roc_auc_score(d.Label.values[v]>1,p[:len(v)])
    info=dict(name=name,backbone=NAMES[name],key=key,seed=seed,trainable=count,blocks=layers,
        lr=rates,losses=losses,swa=[r[1] for r in best],batch=bs,accum=accum,bf16=gpu,
        peak_gib=torch.cuda.max_memory_allocated()/2**30 if gpu else 0.,delta_prompt=0.,
        seconds=time.monotonic()-start,auc=auc,zero_overlap=True)
    path=MODELS/f'{name}_{key}_{seed}.npz'
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,tr=t,va=v,ids=d.id.values[q],pred=pred,logits=out.numpy(),info=json.dumps(info))
    path.with_suffix('.tmp').replace(path)
    print('finished',name,key,seed,auc,info['seconds'],info['peak_gib'],flush=True)
    return info

def launch():
    MODELS.mkdir(parents=True,exist_ok=True)
    begin=time.monotonic()
    end=begin+LIMIT-float(os.getenv('WP1_ELAPSED','0'))
    torch.set_num_threads(4)
    dev=device('--cpu' in sys.argv)
    d=records()
    txt=json.loads((PREV/'rich_v4_s23.json').read_text(encoding='utf8'))
    assert list(cards(d))==txt
    folds=paired(d)
    def fit(n,k,seed=42):
        path=MODELS/f'{n}_{k}_{seed}.npz'
        if path.exists(): return json.loads(str(np.load(path)['info']))
        bs={'ce':4,'bge':8,'specter':16}[n]
        while bs:
            try:
                return run_fold(d,txt,folds[k],n,k,seed,dev,bs,end)
            except torch.cuda.OutOfMemoryError:
                bs//=2
                print('smaller batch',bs,flush=True)
            finally:
                clear()
        raise RuntimeError('Out of memory')
    pilots={n:fit(n,'pair0') for n in NAMES}
    bi=sorted(['bge','specter'],key=lambda n:-pilots[n]['auc'])
    chosen=[n for n in ['ce',bi[0]] if pilots[n]['auc']>=.780]
    if pilots[bi[1]]['auc']>=.785: chosen.append(bi[1])
    print('passed pilot',chosen,flush=True)
    complete=[]
    for n in chosen:
        missing=sum(not (MODELS/f'{n}_pair{j}_42.npz').exists() for j in range(5))
        if time.monotonic()+missing*pilots[n]['seconds']>end: continue
        folds1=[fit(n,'pair'+str(j)) for j in range(5)]
        complete.append(n)
        if n=='ce' and sum(r['seconds'] for r in folds1)<1320 and time.monotonic()+5*pilots[n]['seconds']<end:
            for j in range(5): fit(n,'pair'+str(j),1042)
    if 'ce' in complete and not (MODELS/'ce_pair4_1042.npz').exists() and time.monotonic()+5*pilots['ce']['seconds']<end:
        for j in range(5): fit('ce','pair'+str(j),1042)
    for n in sorted(complete,key=lambda a:pilots[a]['seconds']):
        missing=sum(not (MODELS/f'{n}_l2t{j}_42.npz').exists() for j in range(5))
        if time.monotonic()+missing*pilots[n]['seconds']<end:
            for j in range(5): fit(n,'l2t'+str(j))
    elapsed=time.monotonic()-begin
    (MODELS/'completed.json').write_text(json.dumps(dict(elapsed=elapsed,complete=complete),indent=2))
    print('WP1 time',elapsed,flush=True)

if __name__=='__main__':
    launch()
