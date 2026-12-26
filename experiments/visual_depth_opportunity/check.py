"""P234. Source ranks are linked in evaluation only. Do not load any images."""
import hashlib,json,re
from pathlib import Path
import numpy as np
D=Path('ket-qua/anh-anh');P=D/'P234'
rd=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
experiments={'P207':[('TextQOff','TextNative'),('NativeQOff','CLIP'),('Best202','SketchOn')],'P205':[('PL','BothL')],'P208':[('ProfileP','Best202')]}
experiments['P210']=[(t+'01',t+'11') for t in ('DP','DD','PP','PD')]
W=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)

def load(t):
 d=D/t;v=rd(d/'validation.json');assert v['baseline_exact'] and v['N']==14179 and sha(d/'visual.tgz')==v['bundle']
 Q=[];Y=[];items=[];names=None;edges={};counts=[];bands=[];floor=[]
 for g in v['shards']:
  fs=sorted((d/'segments'/str(g['shard'])).glob('*.npz'))
  assert len(fs)==len(g['segments'])==71 and g['exit']==0
  for f,h in zip(fs,g['segments']):
   m=rd(f.with_suffix('.json'));assert sha(f)==m['sha']==h and m['gallery_sha']==v['gallery']
   if names is None:names=m['modes']
   assert names==m['modes']
   with np.load(f)as z:
    Q.extend(z['sketches']);Y.extend(z['class_ids']);a=z['path_data'];b=a[:,7]
    floor.append(a[:,[3,4],0,0])
    np.testing.assert_allclose(a[:,:3,0,0].sum(1)+z['ap_all'][:,0],1,rtol=0,atol=5e-7)
    np.testing.assert_allclose(a[:,3:5,0,0].sum(1),a[:,0,0,0],atol=1e-10)
    counts.extend(z['joint'].sum((1,2,3)))
    for pair in experiments[t]:
     i,j=[names.index(u) for u in pair]
     if [i,j] in m['pairs']:ix=m['pairs'].index([i,j]);cols=[0,1,4,5]
     else:ix=m['pairs'].index([j,i]);cols=[1,0,5,4]
     edges.setdefault(pair,[]).append(z['pair_changes'][:,ix][:,cols].astype(float))
    bands.append(np.stack([z[key] for key in ('ap1_100','ap101_200','ap201_1000','ap1001_end')],2))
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
 bands=np.concatenate(bands); np.testing.assert_allclose(bands.sum(2),AP,rtol=0,atol=5e-7)
 return np.concatenate(floor),bands,{e:np.concatenate(l) for e,l in edges.items()},Q,y,v['gallery'],R,names,b,float(err)


def stats(x,y,weight):
    n=np.bincount(y); by=np.bincount(y,weights=x)/n
    u=weight*by
    loo=(u.sum()-u)/(weight.sum()-weight)
    ci=np.quantile((W@u)/(W@weight),[.025,.975])
    return dict(mean=u.sum()/weight.sum(),ci=ci.tolist(),classes=by.tolist(),up=int(sum(by>0)),down=int(sum(by<0)),loo=[loo.min(),loo.max()])

def tighten(bands,lower,R):
 H=np.r_[0,np.cumsum(1./np.arange(1,17101))]
 def credit(h,a,k):return k+(h-a)*(H[a+k]-H[a])
 tight=lower.copy()
 for r in np.unique(R):
  sel=R==r;val=bands[sel].astype(float)*r
  K=np.arange(r+1);h=r-K;eps=1e-6*r
  # The deep prefix contains h positives before rank 1001.
  min_sum=credit(h,17100-K,K);max_sum=credit(h,1000,K)
  y=val[:,0,3,None]
  ok=(min_sum<=y+eps)&(max_sum>=y-eps)
  # Any subset of k relevant IDs has j-th precision >= j/(N-R+j).
  min_any=credit(0,17100-r,K)
  ok&=(min_any<=val[:,:,3].min(1)[:,None]+eps)&(min_any[::-1]<=val[:,:,:3].sum(2).min(1)[:,None]+eps)
  lo=hi=np.zeros((len(val),1),int)
  for j,(a,z) in enumerate([(0,100),(100,200),(200,1000)]):
   k=K[:min(r,z-a)+1];y=val[:,0,j,None]
   valid=(credit(lo,z-k,k)<=y+eps)&(credit(hi,a,k)>=y-eps)
   assert valid.any(1).all()
   lo=lo+valid.argmax(1)[:,None];hi=np.minimum(r,hi+len(k)-1-valid[:,::-1].argmax(1)[:,None]);hi=np.minimum(hi,z)
  ok&=(lo<=h)&(hi>=h)
  ok&=(K>=np.rint(r*lower[sel,0,None]))&(h>=np.rint(r*lower[sel,1,None]))
  assert ok.any(1).all()
  tight[sel]=np.column_stack([ok.argmax(1),ok[:,::-1].argmax(1)])/r
 assert (tight>=lower-1e-12).all()
 return tight

def main():
 out=dict(code=sha(Path(__file__)),plan=sha(P/'plan.md'),results={})
 ref=None
 for t,pairs in experiments.items():
  floor,bands,E,Q,y,g,R,names,b,err=load(t)
  if ref is None:ref=(Q,y,g,R,b[:,:2].copy())
  assert g==ref[2] and Q==ref[0]
  for actual,expected in zip((y,R,b[:,:2]),(ref[1],ref[3],ref[4])):
   np.testing.assert_array_equal(actual,expected)
  out[t]=dict(data=sha(D/t/'validation.json'),err=err)
  weight=R.astype(float)*(17100-R);n=np.bincount(y)
  for i,j in pairs:
   s = b[:,names.index(i)]-b[:,names.index(j)]
   v = E[i,j]; assert v.min()>=0
   x=b[:,names.index(j),6];z=b[:,names.index(i),6]
   ok=(x>1e-5)&(z>1e-5)
   ds=100*s[:,5];diff=100*(bands[:,names.index(i)]-bands[:,names.index(j)])
   mass=np.stack([bands[:,:,3],bands[:,:,:3].sum(2)],axis=2)
   before=mass[:,names.index(j)]
   delta=mass[:,names.index(i)]-before
   count=R[y,None]
   lower=np.ceil((np.maximum(mass.max(1),mass[:,0]+floor)-1e-6)*count)/count
   if i==pairs[0][0]: tight=tighten(bands,lower,R[y])
   lower=tight
   upper=1-lower[:,::-1]
   assert (lower<=upper+1e-10).all() and (lower>=0).all()
   key=i+'-'+j;out['results'][key]={}
   for label,take in [('positive',ok),('shrink',ok&(z<x))]:
    row={};out['results'][key][label]=row
    for test,base in [('volume',0),('room',before)]:
     def pool(val):return np.stack([np.bincount(y,weights=take*d)for d in val.T],axis=1)
     num,lo,hi=pool(delta),pool(lower-base),pool(upper-base)
     valid=(lo>0).all(1)
     assert ((W@lo)>0).all() and (lo.sum(0)>0).all()
     def interval(a,b,c):
      low=np.minimum(a/b,a/c);high=np.maximum(a/b,a/c)
      return 100*np.stack([low[...,0]-high[...,1],high[...,0]-low[...,1]],axis=-1)
     ci=interval(W@num,W@lo,W@hi);db=interval(num.sum(0),lo.sum(0),hi.sum(0));cls=interval(num[valid],lo[valid],hi[valid])
     row[test]=dict(valid=int(valid.sum()),range=db.tolist(),ci=[np.quantile(ci[:,0],.025),np.quantile(ci[:,1],.975)],up=int(sum(cls[:,0]>0)),down=int(sum(cls[:,1]<0)),lo=lo.sum(0).tolist(),hi=hi.sum(0).tolist(),num=num.sum(0).tolist())
    print(key,label,[np.round(x['range']+x['ci']+[x['up']],2).tolist()for x in row.values()])
 (P/'decision.json').write_bytes(json.dumps(out,indent=2,allow_nan=False,sort_keys=True).encode())
if __name__=='__main__':main()
