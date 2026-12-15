import json
import sys
import numpy as np
from .data import load,prepare,ROOT,PREV,foldset,simple,value
from .fusion import run
from src.session24.inputs import scores

def fit(z,name):
    result,audit,prior,prior_test=run(z,name,reference=name=='science')
    for k,p in result.items(): print(name,k,scores(p[:-596],z['y_ge']),flush=True)
    np.savez_compressed(ROOT/(name+'.npz'),**result,prior=prior,prior_test=prior_test,source=z[name])
    (ROOT/(name+'.json')).write_text(json.dumps(audit,indent=2))

if __name__=='__main__':
    z=load()
    if '--paired-only' in sys.argv:
        # May overlap GPU author and pilot jobs. Final selection checks the
        # combined input again and refits if a second backbone qualifies.
        versions=[foldset(z,'specter','pair',s) for s in (42,1042,2042)]
        assert all(x is not None for x in versions)
        fresh=np.mean(versions,axis=0)
        with np.load(PREV/'models/full_specter.npz') as p:
            combo=.75*fresh+.25*np.vstack([p['oof'],p['test']])
        z['science']=max([fresh,combo],key=lambda x:value(simple(x[:-596],z)))
        fit(z,'science')
    elif '--drop' in sys.argv:
        z['no_s25_ft']=np.empty(0)
        fit(z,'no_s25_ft')
    elif '--pilot' in sys.argv:
        with np.load(PREV/'models/full_specter.npz') as p:
            z['control']=np.vstack([p['oof'],p['test']])
        fit(z,'control')
    else:
        info=prepare(z)
        single=ROOT/'specter_only.npz'
        if not single.exists() or not np.array_equal(np.load(single)['source'],z['specter_only']):
            fit(z,'specter_only')
        if not (ROOT/'no_s25_ft.npz').exists():
            z['no_s25_ft']=np.empty(0)
            fit(z,'no_s25_ft')
        (ROOT/'training.json').write_text(json.dumps(info,indent=2))
        saved=ROOT/'control.npz'
        if not saved.exists() or not np.array_equal(np.load(saved)['source'],z['control']):
            fit(z,'control')
        cache=ROOT/'science.npz'
        if not cache.exists() or not np.array_equal(np.load(cache)['source'],z['science']):
            fit(z,'science')
