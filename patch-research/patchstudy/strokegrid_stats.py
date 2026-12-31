import numpy as np,hashlib,json
from pathlib import Path

def summarize(root,j):
 path=root/f'strokegrid_{j}.npz';sha=hashlib.sha256(path.read_bytes()).hexdigest()
 assert sha in (root/'strokegrid.log').read_text()
 z=np.load(path);x=z['x'].astype(float);ap=z['ap'];n=len(ap)
 assert n==[14179,12694][int(j)-1] and x.shape==(n,12,10)
 fp=ap[:,0];win=ap[:,2:]>fp[:,None];U,y=np.unique(z['y'],return_inverse=True);y=y.ravel();k=len(U)
 cos,good,bad=x[:,:,1:4].transpose(2,0,1);ink=x[:,:,4]>0;match=x[:,:,5]>0
 assert (match<=ink).all() and (np.diff(cos,axis=1)<=0).all()
 assert (x[:,:,0][match]!=x[:,:,6][match]).all() and (x[:,:,9][match]<=.5).all()
 assert np.max(abs(np.log2(x[:,:,7][match]/x[:,:,8][match])))<1.00001
 W=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000)
 def ci(vals,keep):
    num=np.bincount(y[keep],weights=vals[keep],minlength=k);den=np.bincount(y[keep],minlength=k)
    lo,hi=np.quantile((W@num)/(W@den),[.025,.975]);return [vals[keep].mean(),lo,hi,int((num>0).sum())]
 def auc(mask):
    pairs=(mask&win)[:,:,None]&(mask&~win)[:,None,:];count=pairs.sum((1,2));ok=count>0
    def one(s):
        d=s[:,:,None]-s[:,None,:];v=(((d>0)+.5*(d==0))*pairs).sum((1,2))/np.maximum(1,count)
        for i in np.flatnonzero(ok)[::137]:
            u=s[i,mask[i]&win[i]];b=s[i,mask[i]&~win[i]]
            assert abs(v[i]-np.mean([.5 if a==h else float(a>h) for a in u for h in b]))<1e-8
        return v
    a,c=one(good),one(cos)
    out=dict(eligible=int(mask.sum()),nonempty=int(mask.any(1).sum()),queries=int(ok.sum()),classes=len(np.unique(y[ok])),right=a[ok].mean(),cos=c[ok].mean(),vs_cos=ci(a-c,ok))
    if mask is match:
        b=one(bad);delta=((good-bad)*mask).sum(1)/np.maximum(1,mask.sum(1))
        out.update(wrong=b[ok].mean(),vs_wrong=ci(a-b,ok),geometry=ci(delta,mask.any(1)))
    return out
 return dict(split=j,n=n,k=k,sha=sha,digest=str(z['rgb']),kd=float(z['kd'].max()),matched=auc(match),visible=auc(ink),baseline=ap[:,:2].mean(0,dtype=float).tolist(),prec=z['precision'][:,:2].mean(0,dtype=float).tolist(),oracle=np.maximum(ap[:,2:].max(1),fp).mean(dtype=float))
