from pathlib import Path
import hashlib,numpy as np,json

def summarize(z):
    ap=z['ap'].astype(float);pr=z['pr'].astype(float);y=z['y'];n=len(y);k=len(np.unique(y))
    f=ap[:,0];a=ap[:,1:];cos=z['cos'];votes=z['votes'];s=z['sign'];i,j=np.triu_indices(49,1);q=np.arange(n)
    assert s.shape==(n,len(i)) and (abs(s)<=1).all()
    for r in range(49):
        recal=24.+.5*(s[:,i==r].sum(1)-s[:,j==r].sum(1))
        assert (votes[:,r]==recal).all()
    w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000)
    def ci(d,labels=y):
        counts=np.bincount(labels,minlength=k);sums=np.bincount(labels,weights=d,minlength=k)
        interval=np.quantile((w@sums)/(w@counts),[.025,.975]);return [float(d.mean()),*interval.tolist(),int(sum(sums>0))]
    old=cos.argmax(1);new=votes.argmax(1);base=a[q,old];method=a[q,new]
    win=a>f[:,None];m=win[:,i]!=win[:,j];num=m.sum(1);good=num>0
    ref=np.sign(cos[:,i]-cos[:,j]);gt=np.sign(a[:,i]-a[:,j]);oc=ref*gt;nc=s*gt
    def pair(v):return ((v*m).sum(1)/num.clip(1))[good]
    out=dict(n=n,classes=k,fp=f.mean(),fp_p=pr[:,0].mean(),oracle=a.max(1).mean(),different=int((old!=new).sum()),ties=int(((votes==votes.max(1,keepdims=True)).sum(1)>1).sum()),ap_diff=ci(method-base),eligible=int(sum(good)),pairs=int(m.sum()),old_auc=ci(pair(.5+.5*oc),y[good]),new_auc=ci(pair(.5+.5*nc),y[good]),auc_diff=ci(pair(.5*(nc-oc)),y[good]),fixed=int((m&(nc>oc)).sum()),broken=int((m&(nc<oc)).sum()),err=float(z['err']),kd=float(z['kd'].max()),rgb=str(z['rgb']))
    for name,idx in [('nearest',old),('pair47',new)]:
        score=a[q,idx];d=score-f;greater=(a>score[:,None]).sum(1);equal=(a==score[:,None]).sum(1)
        out[name]=dict(ap=score.mean(),p=pr[q,idx+1].mean(),vs_fp=ci(d),better=int(sum(d>0)),worse=int(sum(d<0)),gain10=int(sum(d>=10)),loss10=int(sum(d<=-10)),top3=np.clip((3-greater)/equal,0,1).mean(),top1=np.clip((1-greater)/equal,0,1).mean(),oracle_gate=np.maximum(f,score).mean(),loss_budget=np.maximum(0,-d).mean(),avg_rank=(1+greater+(equal-1)/2).mean())
    return out

def output(j):
    r=Path('/content/fp80_b32/patchstudy');p=r/f'pair47_{j}.npz';sha=hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha in (r/'pair47.log').read_text()
    d=summarize(np.load(p));d['sha256']=sha;text=json.dumps(d,allow_nan=False)
    print('PAIR47STATS',hashlib.sha256(text.encode()).hexdigest(),text)
if __name__=='__main__':
    import sys,time
    for j in '12':
        for _ in range(75):
            if f'saved {j} ' in Path('pair47.log').read_text():break
            time.sleep(2)
        else:raise TimeoutError(j)
        output(j)
    print('STATS-DONE')
