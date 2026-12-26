"""P231. Source ranks are linked in evaluation only. Do not load any images."""
import hashlib,json,re
from pathlib import Path
import numpy as np
D=Path('ket-qua/anh-anh');P=D/'P231'
rd=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
experiments={'P207':[('TextQOff','TextNative'),('NativeQOff','CLIP'),('Best202','SketchOn')],'P205':[('PL','BothL')],'P208':[('ProfileP','Best202')]}
experiments['P210']=[(t+'01',t+'11') for t in ('DP','DD','PP','PD')]
W=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)

def load(t):
 d=D/t;v=rd(d/'validation.json');assert v['baseline_exact'] and v['N']==14179 and sha(d/'visual.tgz')==v['bundle']
 Q=[];Y=[];items=[];names=None;edges={};counts=[]
 for g in v['shards']:
  fs=sorted((d/'segments'/str(g['shard'])).glob('*.npz'))
  assert len(fs)==len(g['segments'])==71 and g['exit']==0
  for f,h in zip(fs,g['segments']):
   m=rd(f.with_suffix('.json'));assert sha(f)==m['sha']==h and m['gallery_sha']==v['gallery']
   if names is None:names=m['modes']
   assert names==m['modes']
   with np.load(f)as z:
    Q.extend(z['sketches']);Y.extend(z['class_ids']);a=z['path_data'];b=a[:,7]
    counts.extend(z['joint'].sum((1,2,3)))
    for pair in experiments[t]:
     i,j=[names.index(u) for u in pair]
     if [i,j] in m['pairs']:ix=m['pairs'].index([i,j]);cols=[0,1,4,5]
     else:ix=m['pairs'].index([j,i]);cols=[1,0,5,4]
     edges.setdefault(pair,[]).append(z['pair_changes'][:,ix][:,cols].astype(float))
    items.append(np.stack([b[:,:,0],b[:,:,1],b[:,:,2],b[:,:,3],b[:,:,5],z['ap_all'],a[:,5,:,0],b[:,:,4]],2))
 assert len(Q)==len(set(Q))==14179 and len(set(Y))==25
 y=np.array(Y);b=np.concatenate(items);assert np.isfinite(b).all()
 G,C,A,I,V,AP,M,L=b.transpose(2,0,1)
 assert ((G>=C)&(C>=1)&(G<=17100)&(G==G.round())&(C==C.round())).all()
 # I=source-others, M=positives-negatives, L=others-negatives. Hence M-L=I/R.
 R=np.rint([np.median((I/(M-L))[y==j])for j in range(25)]).astype(int)
 assert R.sum()==17100 and R.min()>1
 N=R[y,None];assert (C<=N).all() and (G-C<=17100-N).all()
 np.testing.assert_allclose(M-L,I/N,atol=1e-12,rtol=0)
 err=abs(V+C/(G*N)-AP).max();assert err<=4*np.finfo(np.float32).eps
 np.testing.assert_array_equal(counts, R[y]*(17100-R[y]))
 return {e:np.concatenate(l) for e,l in edges.items()},Q,y,v['gallery'],R,names,b,float(err)


def stats(x,y,weight):
    n=np.bincount(y); by=np.bincount(y,weights=x)/n
    u=weight*by
    loo=(u.sum()-u)/(weight.sum()-weight)
    ci=np.quantile((W@u)/(W@weight),[.025,.975])
    return dict(mean=u.sum()/weight.sum(),ci=ci.tolist(),classes=by.tolist(),up=int(sum(by>0)),down=int(sum(by<0)),loo=[loo.min(),loo.max()])

def verify():
    rng=np.random.default_rng(42); test=0.
    for k in range(2,16):
        r=rng.integers(1,20,size=k); s=rng.normal(size=(k,k));pi=r/r.sum()
        a=s.diagonal(); g=(a[:,None]+a[None,:]-s-s.T)/2
        expected=pi@g@pi/(1-pi@pi)
        for b in (s,s+rng.normal(size=(1,k))+rng.normal(size=(k,1))):
            m=(b.diagonal()-b@pi)/(1-pi)
            test=max(test,abs(np.average(m,weights=pi*(1-pi))-expected))
    assert test<1e-12
    return test

def main():
 out=dict(code=sha(Path(__file__)),plan=sha(P/'plan.md'),test=verify(),results={})
 ref=None
 for t,pairs in experiments.items():
  E,Q,y,g,R,names,b,err=load(t)
  if ref is None:ref=(Q,y,g,R,b[:,:2].copy())
  assert g==ref[2] and Q==ref[0]
  for actual,expected in zip((y,R,b[:,:2]),(ref[1],ref[3],ref[4])):
   np.testing.assert_array_equal(actual,expected)
  out[t]=dict(data=sha(D/t/'validation.json'),err=err)
  weight=R.astype(float)*(17100-R);n=np.bincount(y)
  for i,j in pairs:
   s = b[:,names.index(i)]-b[:,names.index(j)]
   v = E[i,j]; assert v.min()>=0
   values=dict(margin=stats(s[:,6],y,weight),mAP=stats(100*s[:,5],y,n),
      wins=stats(100*(v[:,0]-v[:,1])/weight[y],y,weight),
      unweighted=stats(s[:,6],y,n),change=v.sum(0).astype(int).tolist())
   out['results'][i+'-'+j]=values
   print(i,j,*[(j,round(z['mean'],6),np.round(z['ci'],6).tolist(),z['up'],z['down']) for j,z in values.items() if isinstance(z,dict)])
 out['R']=R.tolist();out['N']=n.tolist();out['gallery']=g
 (P/'decision.json').write_bytes(json.dumps(out,indent=2,allow_nan=False,sort_keys=True).encode())
if __name__=='__main__':main()
