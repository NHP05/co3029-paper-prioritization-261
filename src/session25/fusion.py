"""Cross-fitted late fusion conditional on frozen base predictions."""
import numpy as np
from scipy.special import logit,expit,softmax
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression,Ridge
from threadpoolctl import threadpool_limits
from src.session23.meta import conditional,moments
from src.session24.fusion import raw,aucs,partitions,rates,year,calibrate,apply
from src.session24.inputs import p7,LEGEND

PILLARS=['P_NEW_SCI_ENC','P_LEGACY_5ENC','P_CLEAN10_DM','P_STAGE1_TAB_ICL']
A=np.array([(a,b,c,20-a-b-c) for a in range(2,18) for c in range(3,21-a)
            for b in range(21-a-c)],float)/20
B=A[(A[:,3]==0)&(A[:,2]<=.25)&(A[:,1]>0)]
NO=np.array([(0,b,c,20-b-c) for c in range(3,21) for b in range(21-c)],float)/20
# S23 mixed_dual carries 20% clean. C reserves 15% clean.
D=np.array([(a,b,20-a-b) for a in range(1,19) for b in range(1,20-a)
            if 3*a+4*b>=48],float)/20
D12=D[(D[:,0]*.12+D[:,1]*.20)>=.12-1e-10]

def logs(x):
    return np.log(x.clip(1.e-7))

def blend(c,w):
    return softmax(np.einsum('nmc,m->nc',logs(c),w),axis=1)

def corr(g,y):
    r=rankdata(g,axis=0)
    r-=r.mean(0)
    t=rankdata(y)
    t-=t.mean()
    return (t@r)/np.maximum(1e-9,np.linalg.norm(t)*np.linalg.norm(r,axis=0))

def quality(x,y):
    b=y>1
    ll=-logs(x[np.arange(len(y)),:,y+1]).mean(0)
    return softmax(40*aucs(x[:,:,0],b)+18*corr(x[b,:,1],y[b])-16*ll)

def pillar(x,y,v,inner):
    # Fit calibration on predictions that did not participate in estimating their weights.
    if x.shape[1]==1:
        pred=x[:,0,2:]
        weights=np.ones(1)
    else:
        pred=np.empty((len(y),5))
        for i,j in inner:
            pred[j]=blend(x[j,:,2:],quality(x[i],y[i]))
        weights=quality(x,y)
    temp,bias=calibrate(pred,y)
    val=blend(v[:,:,2:],weights)
    return p7(apply(val,temp,bias)),dict(weights=weights.tolist(),temp=temp,bias=bias.tolist())

def select_grid(c,y,W):
    """Rank every weight vector on training rows only. Coarse simplex, no test diagnostics."""
    logits=logs(c)
    b=y>1
    score=[]
    for part in np.array_split(W,(len(W)+95)//96):
        probs=softmax(np.einsum('nmc,km->nkc',logits,part,optimize=True),axis=2)
        ll=-logs(probs[np.arange(len(y)),:,y-1]).mean(0)
        score.extend(.45*aucs(1-probs[:,:,0],b)+.35*corr(conditional(probs[b]),y[b])-.55*ll)
    return W[np.argmax(score)]

def weighted(x,w):
    return np.c_[logit(x[:,:,0].clip(.001,.999))@w,x[:,:,1]@w,blend(x[:,:,2:],w)]

def split(tr,y,groups,seed):
    return list(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(tr,y,groups[tr]))

def raw_level(z,t,q,y,science,seed):
    # Each row of the input to weight selection comes from its own inner validation block.
    groups=z['group']
    inner=split(t,y,groups,seed)
    drop=science=='no_s25_ft'
    stacks=[['clean' if drop else science],LEGEND[:5],['clean'],LEGEND[5:-1]]
    train=[]
    val=[]
    meta={}
    for name,keys in zip(PILLARS,stacks):
        x=np.stack([z[k] for k in keys],axis=1)
        pred=np.zeros((len(t),7))
        for i,j in inner:
            sub=split(t[i],y[i],groups,seed+7) if len(keys)>1 else []
            pred[j],_=pillar(x[t[i]],y[i],x[t[j]],sub)
        out,meta[name]=pillar(x[t],y,x[q],inner)
        train.append(pred)
        val.append(out)
    X=np.stack(train,axis=1)
    V=np.stack(val,axis=1)
    result={}
    for arch,grid in [('A',A),('B',B)]:
        if drop: grid=NO if arch=='A' else NO[(NO[:,3]==0)&(NO[:,2]<=.25)]
        w=select_grid(X[:,:,2:],y,grid)
        result[arch]=weighted(V,w)
        meta[arch]=w.tolist()
    # Rerun S24's two fits with a fixed clean reserve and no focal cross-encoder.
    # Also measure the same stack on four calibrated pillars.
    names=['dual','unified']+([] if drop else [science])+LEGEND[:-1]
    for key,xx,vv in [('C_direct',np.stack([z[k][t] for k in names],1),np.stack([z[k][q] for k in names],1)),
                      ('C4',X[:,int(drop):],V[:,int(drop):])]:
        stack=np.concatenate([xx,vv])
        out,info=raw(stack,y,np.arange(len(t)),len(t)+np.arange(len(q)),np.zeros(stack.shape[1]))
        clean=weighted(V,np.array([0.,0.,1.,0.]))
        result[key]=np.c_[.85*out[:,:2]+.15*clean[:,:2],
             blend(np.stack([out[:,2:],clean[:,2:]],1),np.array([.85,.15]))]
        w=np.mean([info[k] for k in ('caruana','l2','binary','gain')],axis=0)
        if drop: w=np.insert(w,2 if key=='C_direct' else 0,0.)
        if key=='C_direct': w=np.array([w[2],w[3:8].sum(),w[:2].sum(),w[8:].sum()])
        meta[key]=(.85*w+.15*np.array([0,0,1,0])).tolist()
        meta[key+'_coefficients']=info
    # Only historical 5x5 sources participate in the high-dimensional C fit.
    # New science and clean10 are reserved for the final logit blend.
    stack=np.stack([z[k] for k in LEGEND[:-1]],1)
    result['old'],meta['old_fit']=raw(stack,y,t,q,np.zeros(stack.shape[1]))
    result['science']=V[:,0]
    result['clean']=V[:,2]
    return result,meta

def decode(oof,out,y):
    temp=calibrate(oof[:,2:],y)
    pos=y>1
    binary=LogisticRegression(C=.5).fit(oof[:,:1],pos)
    gain=Ridge(.12).fit(oof[pos,1:2],(y[pos]-1)/4)
    def heads(x):
        c=apply(x[:,2:],*temp)
        p=binary.predict_proba(x[:,:1])[:,1]
        g=(.8*gain.predict(x[:,1:2])+.2*conditional(c)).clip(.255,.995)
        dual=moments(c,p,g)
        return c,softmax(.5*(logs(dual)+logs(c)),axis=1)
    return heads(oof),heads(out),dict(temp=temp[0],bias=temp[1].tolist())

def nested(z,t,q,y,science,fold,reference):
    venue=np.r_[z['venue_ge'],z['venue_test']]
    inner=split(t,y,z['group'],42+fold)
    train={}
    for j,(a,b) in enumerate(inner):
        pred,_=raw_level(z,t[a],t[b],y[a],science,70+10*fold+j)
        for key,c in pred.items():
            train.setdefault(key,np.zeros((len(t),7)))[b]=c
    test,meta=raw_level(z,t,q,y,science,42+fold)
    outputs={}
    diffs=[]
    def correct(key,oof,out):
        corrected=year(out,y,t,q,venue,z['years'],oof)
        other=venue[q]!='lpnmr'
        diffs.append(float(np.abs(corrected[other]-out[other]).max()))
        outputs[key]=corrected
    for key,row in test.items():
        if key in ('old','science','clean'): continue
        (u,h),(v,k),meta[key+'_cal']=decode(train[key],row,y)
        if key in ('A','B'): correct(key+'_unified',u,v)
        correct(key,h,k)
    # C OOF for tri-blending uses only the fits excluding each inner block.
    # A further split fits the dual calibration without that block.
    base=np.zeros((len(t),5))
    for a,b in inner:
        base[b]=decode(train['old'][a],train['old'][b],y[a])[1][1]
    _,(_,cv),meta['old_cal']=decode(train['old'],test['old'],y)
    def hierarchical(x,legacy,w):
        return blend(np.stack([x['science'][:,2:],legacy,x['clean'][:,2:]],1),w)
    pool=np.array([(f,1-f-c,c) for f in ([0.] if science=='no_s25_ft' else [.10,.15,.20,.25])
                   for c in [.12,.15,.20]])
    x=np.stack([train['science'][:,2:],base,train['clean'][:,2:]],1)
    w=select_grid(x,y,pool)
    meta['C_nested']=w.tolist()
    calibrated=np.zeros_like(base)
    for a,b in inner:
        calibrated[b]=blend(x[b],select_grid(x[a],y[a],pool))
    temp=calibrate(calibrated,y)
    cv_selected=apply(hierarchical(test,cv,w),*temp)
    base_selected=np.zeros_like(calibrated)
    for a,b in inner:
        base_selected[b]=apply(calibrated[b],*calibrate(calibrated[a],y[a]))
    correct('C_nested',apply(calibrated,*temp),cv_selected)
    for key,floor,f in [('C12_low',.12,.10),('C12_high',.12,.20),('C12',.12,.15),('C',.15,.15)]:
        fresh=0. if science=='no_s25_ft' else f
        w=[fresh,1-fresh-floor,floor]
        meta[key]=w
        fit=hierarchical(train,base,w)
        val=hierarchical(test,cv,w)
        correct(key,fit,val)
        if key=='C12': base12,cv12=fit,val
    base,cv=fit,val
    branches=[('D','hedge')]
    if reference: branches.append(('D_reference','reference'))
    branches.extend([('D12','hedge'),('D_nested','hedge')])
    if reference: branches.append(('D_nested_reference','reference'))
    for key,hname in branches:
        grid=D
        if key=='D12': base,cv,grid=base12,cv12,D12
        if key.startswith('D_nested'): base,cv,grid=base_selected,cv_selected,D12
        x=np.stack([base,z['mixed_dual'][t,2:],z[hname][t,2:]],1)
        v=np.stack([cv,z['mixed_dual'][q,2:],z[hname][q,2:]],1)
        w=select_grid(x,y,grid)
        meta[key]=w.tolist()
        oof=np.zeros_like(base)
        for a,b in inner:
            oof[b]=blend(x[b],select_grid(x[a],y[a],grid))
        temp=calibrate(oof,y)
        correct(key,apply(oof,*temp),apply(blend(v,w),*temp))
        meta[key+'_cal']=dict(temp=temp[0],bias=temp[1].tolist())
    meta.update(non_lpnmr_max_abs_diff=max(diffs),inner_oof_temp=True)
    return outputs,meta

def run(z,science='science',reference=True):
    n=len(z['y_ge'])
    data={}
    prior=np.zeros((n,4))
    audit=[]
    with threadpool_limits(1):
        for fold,(t,v) in enumerate(partitions(z)):
            q=np.r_[v,np.arange(n,n+596)]
            y=z['y_ge']
            prior[v]=rates(z['venue_ge'][t],y[t])
            pred,m=nested(z,t,q,y[t],science,fold,reference)
            changed=y.copy()
            changed[v]=1+changed[v]%5
            chk,_=nested(dict(z,y_ge=changed),t,q,changed[t],science,fold,reference)
            delta=max(float(np.max(abs(pred[k]-chk[k]))) for k in pred)
            assert delta==m['non_lpnmr_max_abs_diff']==0
            audit.append(dict(**m,delta_oof=delta))
            for k,c in pred.items():
                a=data.setdefault(k,np.zeros((n+596,5)))
                a[v]=c[:len(v)]
                a[n:]+=c[len(v):]/5
            print(science,fold,m['A'],m['B'],m['C'],m['D'],flush=True)
    return {k:p7(c) for k,c in data.items()},audit,prior,rates(z['venue_ge'],z['y_ge'])
