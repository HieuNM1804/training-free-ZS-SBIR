from data236 import *
def analyse(k):
 d=R/'linear'/str(k);p=R/str(k);md,info=[json.loads((j/'done.json').read_text())for j in (d,p)];assert all(md[key]==info[key]for key in ['gallery','model','qsha','psha','nq','n'])
 names,y,x,h,v,ids,top=read(k);zs=[np.load(f)for f in sorted(d.glob('[0-9]*.npz'))];a,b,t=[np.concatenate([f[key]for f in zs])for key in ['x','y','top']];assert (b==y).all()and np.isfinite(a).all()
 n=len(names);w=np.random.default_rng(42).multinomial(n,np.full(n,1/n),10000).astype(float)
 def ci(r):return np.round([r.mean(),*np.quantile(w@np.bincount(y,weights=r)/(w@np.bincount(y)),[.025,.975])],4).tolist()
 out={};r=a[:,:,4];ap=100*a[:,:,2].astype(float)
 for i,nm in enumerate(['DSS','DLS','DSL','DLL','CSS','CLS','CSL','CLL']):
  j=i-i%4;m=6 if j==0 else 17
  out[nm]=dict(ap=ap[:,i].mean(),primary=100*float(a[:,i,0].astype(float).mean()),empty=int((r[:,i]==0).sum()),rescue=int(((r[:,j]==0)&(r[:,i]>=100)).sum()),breaks=int(((r[:,i]==0)&(r[:,j]>=100)).sum()),diff=ci(ap[:,i]-ap[:,j]),replicate=ci(ap[:,i]-100*x[:,m,2]),same_top1=float((t[:,i]==top[:,m]).mean()))
 (d/'summary.json').write_text(json.dumps(out,indent=1));return out
