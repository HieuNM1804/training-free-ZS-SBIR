import numpy as np,json
from fetch import *
files=[]
for i in range(2):
 f=D/f'obs{i}.npz';m=rd(D/f'done{i}.json');assert m['sha']==sha(f.read_bytes()) and m['n']==7090-i and max(m['err'],m['ep'])<1e-6 and m['sv']<2e-6 and m['decomp']<1e-5
 files.append(dict(np.load(f,allow_pickle=False)))
h=np.concatenate([x['hist'] for x in files]);assert h.shape==(14179,21)
np.testing.assert_array_equal((h[:,1:3]-h[:,3:5]).sum(0),[2118665210,971904445]);np.testing.assert_array_equal(h[:,9:11].sum(0),[246667,190928]);assert (h[:,3]==h[:,4]).all()
np.testing.assert_allclose(100*(1-h[:,5:7].mean(0)),[63.73882025,66.87006002],atol=1e-5,rtol=0)
co=np.array([1.,-1.,-1.,1.]);mass=h[:,5:9].copy();mass[:,:2]-=mass[:,2:];np.testing.assert_allclose(mass@np.array([1,-1,1,-1]),h[:,5]-h[:,6],atol=1e-11)
S=np.vstack((np.ones(25),1.-np.eye(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)))
def ci(u):
 v=S@u/S.sum(1);return [v[0],*np.percentile(v[26:],[2.5,97.5]),v[1:26].min(),v[1:26].max()]
labels=['old','new','corrected','broken','retained_old','retained_new']
def run(data):
 hist=np.concatenate([x['hist'] for x in data]);ys=hist[:,0].astype(int);n=np.bincount(ys);assert n.min()>0
 U,V,A=[sum(a[k] for a in data) for k in ['U','V','D']];U/=n[:,None,None,None];V/=n[:,None,None];A/=n[:,None,None,None]
 np.testing.assert_allclose(A[:,0].sum(1),np.array([hist[ys==k,15:].mean(0) for k in range(25)]),atol=1e-10)
 def cross(t):return np.einsum('cfw,cahw->cahf',V,t)
 B=cross((U.sum(0)-U)/24);C=cross(U)-B;I=A-B-C;st={}
 for k,F in enumerate(['tangent','chord']):
  st[F]={}
  for name,val in zip(['D','S','C','I'],[A,B,C,I]):
   st[F][name]={l:ci(val[:,k,:,j].sum(1)) for j,l in enumerate(labels)}
  np.testing.assert_allclose(B+C+I,A,atol=1e-12)
 return st,np.stack([A,B,C,I])
stat,head=run(files);half=[run([x])[0] for x in files];d=stat['tangent'];tot=h[:,1:15].sum(0);assert np.all(np.isfinite(head))
passH=d['D']['old'][1]>0 and all(d['S'][u][2]<0 and all(x['tangent']['S'][u][0]<0 for x in half) for u in ['old','broken'])
for key in ('tangent','chord'):
 for l in labels:print(key,l,np.round([stat[key][f][l][:3] for f in ('D','S','C','I')],7).tolist())
print('pass',passH,'loss',mass.mean(0)*100,'ties',tot[10:14],'shards',[x['tangent']['S']['old'][0] for x in half]);print('headS,old',np.round(head[1,:,0,:,0].mean(0),6))
res=dict(passH=bool(passH),stats=stat,half=half,totals=tot.tolist(),ap_mass=(100*mass.mean(0)).tolist());f=D/'decision.json';buf=json.dumps(res,indent=2).encode();assert not f.exists() or f.read_bytes()==buf;f.write_bytes(buf);np.save(D/'class_head.npy',head,allow_pickle=False)
