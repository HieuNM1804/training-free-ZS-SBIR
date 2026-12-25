from pathlib import Path
import numpy as np,sys,hashlib,json
D=Path('ket-qua/anh-anh');d=D/'P196';c=Path(__file__).resolve().parents[3];k='visual-edge-components'
sys.path.insert(0,str(c/k/'experiments'/k.replace('-','_')))
from promote import one,bound
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
f=D/'P194/validation.json';g=D/'P184/group.npy'
assert sha(f)=='02c1ce1f86179637fdf52821ca55eac0d6d0ebf0769a107207d3b198744a1fa1'
assert sha(g)=='91656b46c8e355f60401ec6792eb060b0ca2f51de591df45c6b21289d70aa5d0'
hard=np.load(g);assert hard.sum()==2291
allrows=[];ids=set();qs=[(7,9),(6,8),(12,13),(10,11)]
for i,run in enumerate(read(f)['shards']):
 assert run['shard']==i and run['exit']==0
 for p,h in zip(sorted((f.parent/'segments'/str(i)).glob('*.npz')),run['segments'],strict=True):
  a=read(p.with_suffix('.json'));assert sha(p)==h==a['sha'];sl=slice(2*a['start']+i,2*a['stop']+i,2)
  with np.load(p)as z:
   ids.update(z['sketches']);y=z['class_ids'];n=z['joint'].sum((1,2,3));r=np.rint((17100-np.sqrt(17100**2-4*n))/2).astype(int);assert (r*(17100-r)==n).all()
   ap=z['ap_all'].astype(float)*100;src=z['path_data'][:,7];first=z['tail'][:,:,6].astype(int)
   assert (ap[hard[sl],4]<50).all()
   five=100*np.array([bound.bound(t,5)for t in r]);rows=[]
   for u,v in qs:
    def lift(j):return np.array([one(*x)for x in zip(r,src[:,j,1].astype(int),src[:,j,0].astype(int),first[:,j])])
    x=z['pair_changes'][:,a['pairs'].index([u,v])].astype(np.int64);delta=ap[:,u]-ap[:,v]
    pre=src[:,v,0]-src[:,v,1];post=src[:,u,0]-src[:,u,1];net=x[:,0]-x[:,1]-pre+post
    assert np.all(abs(net)<=(r-1)*(17100-r))
    assert np.all(net==net.astype(np.int64))
    def least(t):
        t=t.astype(np.int64).clip(min=0)
        return (t+17099-r)//(17100-r),(t+r-2)//(r-1)
    np1,nn1=least(net);np2,nn2=least(-net)
    win=(np1>5)&(nn1>5);loss=(np2>5)&(nn2>5)
    assert not (win&loss).any()
    assert np.all((net>5*np.maximum(17100-r,r-1))==win)
    a0=lift(u);b0=lift(v);srcdiff=delta+a0[:,0]-b0[:,1]
    rows.append(np.stack([delta,srcdiff,delta-five,delta*win,delta*loss,delta*(win-.5),delta*((win|loss)-.5),100.*win,100.*loss,np1,nn1,np2,nn2,delta*(win|loss),net,x[:,0],x[:,1],x[:,4],x[:,5]],axis=1))
   allrows.append((np.arange(14179)[sl],y,hard[sl],np.stack(rows,axis=1)))
idx,y,group,values=(np.concatenate(a)for a in zip(*allrows))
assert len(ids)==14179 and np.array_equal(np.sort(idx),np.arange(14179))
assert np.array_equal(group[np.argsort(idx)],hard)
assert np.allclose(values.mean(0)[:,0],[3.06296,3.33,2.9441,.4848],atol=.001)
data=np.zeros((2,25,4,values.shape[-1]));n=np.zeros((2,25),int)
for r,s in enumerate([np.ones(len(idx),bool),group]):
 np.add.at(data[r],y[s],values[s]);np.add.at(n[r],y[s],1)
assert (n>0).all();print(n.sum(1))
out=d/'agg.npz'
if out.exists():
 with np.load(out) as v:
  for key,t in [('data',data),('n',n)]:np.testing.assert_array_equal(v[key],t)
else:np.savez_compressed(out,n=n,data=data)
