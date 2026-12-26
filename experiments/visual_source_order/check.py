"""P224. Source ranks are linked in evaluation only. Do not load any images."""
import hashlib,json,re
from pathlib import Path
import numpy as np
D=Path('ket-qua/anh-anh');P=D/'P224'
rd=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
experiments={'P207':[('TextQOff','TextNative'),('NativeQOff','CLIP'),('Best202','SketchOn')],'P205':[('PL','BothL')],'P208':[('ProfileP','Best202')]}
W=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)

def load(t):
 d=D/t;v=rd(d/'validation.json');assert v['baseline_exact'] and v['N']==14179 and sha(d/'visual.tgz')==v['bundle']
 Q=[];Y=[];items=[];names=None
 for g in v['shards']:
  fs=sorted((d/'segments'/str(g['shard'])).glob('*.npz'))
  assert len(fs)==len(g['segments'])==71 and g['exit']==0
  for f,h in zip(fs,g['segments']):
   m=rd(f.with_suffix('.json'));assert sha(f)==m['sha']==h and m['gallery_sha']==v['gallery']
   if names is None:names=m['modes']
   assert names==m['modes']
   with np.load(f)as z:
    Q.extend(z['sketches']);Y.extend(z['class_ids']);a=z['path_data'];b=a[:,7]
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
 return Q,y,v['gallery'],R,names,b,float(err)

def analyze(y,Q,a,b):
 _,ix,counts=np.unique([re.sub(r'-[0-9]+\.png$','',str(p))for p in Q],return_inverse=True,return_counts=True)
 assert len(counts)==2500
 G,C,A,I,V,AP,M,L=(a-b).T;N=G-C;worse=C>0;gain=np.maximum(V,0);stats={}
 def measure(x,n,h):
  def weighted(w):
   u=np.bincount(y,weights=x*w);v=np.bincount(y,weights=n*w);assert v.min()>0
   ci=np.quantile((W@u)/(W@v),[.025,.975]);up=int(sum(u/v>h));j=(u.sum()-u)/(v.sum()-v)
   return dict(mean=u.sum()/v.sum(),ci=ci.tolist(),above=up,threshold=h,passed=bool(ci[0]>h and up>=17),loo=[j.min(),j.max()])
  return dict(query=weighted(1),equal_sources=weighted(1/counts[ix]))
 stats['H1']=measure(worse*gain*(G<0),worse*gain,.5)
 stats['H2']=measure(worse&(N<0),worse,.5)
 stats['H3']=measure(100*worse*V,worse,0)
 for name,x in [('rank',G),('same',C),('wrong',N),('credit',V*100),('AP',AP*100),('win',A*100)]:
  stats[name]=measure(worse*x,worse,0);stats['all_'+name]=measure(x,np.ones(len(y)),0)
 stats['counts']={str(k):dict(n=int(sum(C*k>0 if k else C==0)),grid=np.histogram2d(np.sign(G[C*k>0 if k else C==0]),np.sign(N[C*k>0 if k else C==0]),bins=([-2,-.5,.5,2],)*2)[0].astype(int).tolist())for k in [-1,0,1]}
 return stats

def main():
 out=dict(code=sha(Path(__file__)),plan=sha(P/'plan.md'))
 for t,pairs in experiments.items():
  Q,y,g,R,m,x,err=load(t);out[t]=dict(error=err,validation=sha(D/t/'validation.json'))
  if t=='P207':base=Q,y,g,R,x,m
  assert Q==base[0] and g==base[2];np.testing.assert_array_equal(y,base[1]);np.testing.assert_array_equal(R,base[3]);shared=sorted(set(m)&set(base[5]));assert len(shared)>=7
  print(t,shared)
  for label in shared:np.testing.assert_array_equal(x[:,m.index(label)],base[4][:,base[5].index(label)])
  for a,b in pairs:
   f=analyze(y,Q,x[:,m.index(a)],x[:,m.index(b)]);out[a+'-'+b]=f
   print(a,b,f['counts']['1'],[(k,f[k]['query']) for k in ('H1','H2','H3')])
 data=(json.dumps(out,indent=1,allow_nan=False)+'\n').encode();f=P/'decision.json'
 if f.exists():assert f.read_bytes()==data
 else:f.write_bytes(data)
if __name__=='__main__':main()
