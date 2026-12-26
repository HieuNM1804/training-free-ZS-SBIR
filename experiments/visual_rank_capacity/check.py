"""P213. Full KD orders only. No predicted scores are altered."""
import json,hashlib
from pathlib import Path
import numpy as np
D=Path('ket-qua/anh-anh');out=D/'P213'
read=lambda p: json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def bounds(f,b,M,g):
    assert min(f.min(),b.min())>=0 and np.max(f+b)<=M
    # For x favorable pairs the compatible interval of a row is [f,M-b].
    # L1 distance to that interval counts forced failures of transitions.
    left=f.max();right=M-b.max()
    if left<=right:return np.zeros(4)
    X=np.unique(np.r_[f,M-b])[:,None]
    gap=np.maximum(0,np.maximum(f-X,X+b-M));miss=gap>0
    return np.array([left-right,gap.sum(1).min(),miss.sum(1).min(),(miss@g).min()])

def load(t):
    p=D/t;v=read(p/'validation.json');assert v['baseline_exact'] and v['N']==14179
    z=[];names=[];meta=None
    for sh in v['shards']:
        parts=sorted((p/'segments'/str(sh['shard'])).glob('*.npz'))
        assert len(parts)==len(sh['segments'])==71 and sh['exit']==0
        for f,h in zip(parts,sh['segments']):
            m=read(f.with_suffix('.json'));assert sha(f)==h==m['sha'];k=(m['modes'],m['pairs'],m['pair_fields'][:2])
            if meta is None:meta=k
            assert k==meta and k[2]==['fixed','broken']
            with np.load(f,allow_pickle=False) as a:
                names.extend(a['sketches']);u=a['path_data']
                R=np.median(u[:,7,:,3]/(u[:,5,:,0]-u[:,7,:,4]),axis=1)
                z.append((a['class_ids'],R,a['ap_all'].astype(float),a['pair_changes'][:,:,:2].astype(np.int64)))
    y,R,ap,c=map(np.concatenate,zip(*z));size=np.rint([np.median(R[y==i])for i in range(25)]).astype(int)
    assert len(set(names))==len(names)==14179 and size.sum()==17100 and abs(R-size[y]).max()<1e-5
    return meta[:2],y,size,ap,c,names

def run():
    ans={};S=None;W=np.random.default_rng(42).multinomial(25,np.full(25,.04),size=10000)
    for t,rows in [('P207',[('NativeQOff','CLIP'),('SketchOn','Best202')]),('P206',[(k,'Best202')for k in ['PProfile','VisualCross','QProfile','CLIP','Psham']])]:
        (modes,pairs),y,size,ap,c,names=load(t)
        if S is None:S=names
        assert S==names
        for a,b in rows:
            i,j=modes.index(a),modes.index(b)
            x=c[:,pairs.index([j,i])] if [j,i] in pairs else c[:,pairs.index([i,j]),::-1]
            gain=np.maximum(0,ap[:,j]-ap[:,i]);qty=size*(17100-size)
            z=np.array([bounds(*x[y==k].T,qty[k],gain[y==k])for k in range(25)])
            total=np.bincount(y,weights=x.sum(1));boot=100*(W@z[:,1])/(W@total)
            ci=np.quantile(boot,[.025,.975]);n=int(sum(z[:,0]>0));key=a+'->'+b
            ans[key]=dict(classes=n,ids_by_class_sum=int(z[:,0].sum()),forced=int(z[:,1].sum()),changes=int(total.sum()),pct=100*z[:,1].sum()/total.sum(),ci95=ci.tolist(),sketches=int(z[:,2].sum()),gain_mass=float(z[:,3].sum()),byclass=z.tolist(),gate=bool(n>=17 and ci[0]>0))
            print(key,n,z.sum(0),ci)
            if a=='NativeQOff':assert n==0
    return ans
if __name__=='__main__':
    result=run();obj=dict(results=result,script=sha(Path(__file__)),plan=sha(out/'plan.md'),inputs={t:sha(D/t/'validation.json') for t in ['P206','P207']})
    b=(json.dumps(obj,indent=2,allow_nan=False)+'\n').encode();f=out/'decision.json'
    if f.exists():assert f.read_bytes()==b
    else:f.write_bytes(b)
