"""Use completed Ext-1 evaluator records only. Run from the workspace."""
import json,hashlib,re
from pathlib import Path
import numpy as np
from cones import lower
D=Path('ket-qua/anh-anh');out=D/'P212'
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()

def load(t):
    folder=D/t;val=read(folder/'validation.json');assert val['baseline_exact'] and val['N']==14179
    A=[];Y=[];S=[];AP=[];R=[];modes=None
    for g in val['shards']:
        files=sorted((folder/'segments'/str(g['shard'])).glob('*.npz'))
        assert len(files)==len(g['segments'])==71 and g['exit']==0
        for f,h in zip(files,g['segments']):
            rec=read(f.with_suffix('.json'));assert sha(f)==h==rec['sha']
            if modes is None:modes=rec['modes']
            assert modes==rec['modes']
            with np.load(f,allow_pickle=False) as z:
                y=z['class_ids'];v=z['path_data'];A.append(np.stack([v[:,5,:,0],v[:,7,:,3]],-1))
                Y.extend(y);AP.append(z['ap_all'].astype(float));R.extend(np.median(v[:,7,:,3]/(v[:,5,:,0]-v[:,7,:,4]),axis=1))
                S.extend(z['sketches'])
    assert len(set(S))==len(S)==14179
    y=np.asarray(Y);R=np.array(R);sizes=np.rint([np.median(R[y==j])for j in range(25)])
    assert sizes.sum()==17100 and np.max(abs(R-sizes[y]))<1e-5
    src,ix=np.unique([re.sub(r'-[0-9]+\.png$','',x)for x in S],return_inverse=True);ix=ix.ravel()
    assert len(src)==2500
    groups=np.split(np.argsort(ix),np.cumsum(np.bincount(ix))[:-1]);labels=np.array([y[g[0]]for g in groups])
    assert all(np.all(y[g]==c)for g,c in zip(groups,labels)) and np.all(np.bincount(labels)==100)
    return S,modes,y,np.concatenate(A),np.concatenate(AP),groups,labels

W=np.random.default_rng(42).multinomial(25,np.full(25,.04),size=10000)
def pct(x,n):
    assert (n>=0).all() and n.sum()>0 and (W@n>0).all()
    boot=100*(W@x)/(W@n)
    return dict(pct=100*x.sum()/n.sum(),ci95=np.quantile(boot,[.025,.975]).tolist(),above5=int(sum(x>.05*n)),byclass=[float(100*v/w) if w else None for v,w in zip(x,n)])

def run():
    z={};ids=None
    for t,rows in [('P207',[('NativeQOff','CLIP'),('SketchOn','Best202')]),('P206',[('PProfile','Best202'),('VisualCross','Best202'),('QProfile','Best202')])]:
        S,modes,y,A,ap,gs,ls=load(t)
        if ids is None:ids=S
        assert S==ids and np.isfinite(A).all() and np.isfinite(ap).all()
        for f,g in rows:
            a,b=map(modes.index,(f,g));w=np.column_stack([np.ones(len(y)),np.maximum(0,ap[:,b]-ap[:,a])])
            v=np.array([lower(A[i,a],A[i,b],w[i]) for i in gs])
            cm=np.stack([v[ls==j].sum(0)for j in range(25)])
            base=np.stack([w[y==j].sum(0)for j in range(25)])
            assert np.all(cm[:,3]<=cm[:,0]+1e-10) and (base>=0).all() and (base[:,0]>0).all()
            k=f+'->'+g;z[k]={};print(k,flush=True)
            for kind,x in [('source',cm[:,0]),('class',cm[:,1:3].min(1)),('signed',cm[:,3])]:
                u,v=pct(x[:,0],base[:,0]),pct(x[:,1],base[:,1]);n=int(x[:,0].sum())
                z[k][kind]=dict(sketch=u,positive_ap=v,count=n,pass_gate=bool(u['ci95'][0]>5 and u['above5']>=17 and v['ci95'][0]>0))
                print(kind,n,np.round([u['pct'],*u['ci95'],u['above5'],v['pct'],*v['ci95']],3),flush=True)
                if f=='NativeQOff':assert n==0
    return z

if __name__=='__main__':
    result=run();record=dict(results=result,sha={str(k.name):sha(k)for k in Path(__file__).parent.glob('*.py')},inputs={t:sha(D/t/'validation.json')for t in ['P206','P207']},plan=sha(out/'plan.md'))
    payload=(json.dumps(record,indent=2,allow_nan=False)+'\n').encode();f=out/'decision.json'
    if f.exists():assert payload==f.read_bytes()
    else:f.write_bytes(payload)
