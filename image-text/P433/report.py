from audit import *
from itertools import combinations
from collections import defaultdict
rows=[['split','var','sample','metric','sources','classes','matched_pairs','control_pairs','dx','dx_control','target','lo','hi','control','clo','chi','difference','dlo','dhi']]
def estimate(z):
 # Last dimension: dx, dAP, dHit, dx*dAP, dx^2. Paired draws for both conditions.
 return np.stack([z[...,1]/z[...,5],z[...,2]/z[...,5],z[...,3]/z[...,4]],-1)
def calc(k,name,key,data):
 grouped=defaultdict(list)
 for (sid,binx),items in data.items():
  a=np.array(items);ok=a[:,0]==1;sel=~ok if key=='exclusive' else np.ones(len(a),bool)
  if ok.any() and sel.any():
   grouped[sid].append((a[ok,1:].mean(0),a[sel,1:].mean(0),ok.sum(),sel.sum()))
 v=[];cc=[];tot=[];valid=[]
 for u,records in grouped.items():
  l,r,c,d=zip(*records);v.append([np.mean(l,axis=0),np.mean(r,axis=0)])
  ix=by_source[u][0];cc.append(y[ix]);valid.append(q[ix]>0);tot.append([sum(c),sum(d)])
 v=np.asarray(v); assert np.isfinite(v).all() and v.shape[1:]==(2,6)
 assert np.max(abs(v[:,0,0]-v[:,1,0]))<(.05 if name=='r' else 1e-9)
 for j,met in enumerate(['AP','hit','slope']):
  use=np.asarray(valid) if j==1 else np.ones(len(v),bool)
  w=v[use];classes,i=np.unique(np.array(cc)[use],return_inverse=True);C=len(classes)
  sums=np.zeros((C,2,6));np.add.at(sums,i,w)
  draws=np.random.default_rng(42).integers(C,size=(10000,C))
  z=estimate(sums[draws].sum(1))[...,j]; obs=estimate(w.sum(0))[...,j]
  def ci(t,b):return [t,*np.quantile(b,[.025,.975])]
  a,b=z.T;l,r=obs
  row=[k+1,name,key,met,len(w),C,*np.array(tot)[use].sum(0),*w[:,:,0].mean(0),*ci(l,a),*ci(r,b),*ci(l-r,a-b)]
  rows.append(row);print(*row[:6],np.round(row[8:],3))
for k in range(2):
 p=A.parent
 f=np.load(p/f'P431/{k}.npz');b=np.load(p/f'P376/{k}.npz');src=np.load(p/f'P291/source{k}.npz')
 y=b['y'];q=b['ranks'][:,0];s=src['src'];m=f['a'][:,:49];n=m.sum(1).astype(float)
 L=json.loads((p/'P376/checks.json').read_text())[k];M=json.loads((p/f'P288/rank288a/{k}/done.json').read_text())
 assert len(s)==L['n'] and np.array_equal(src['y'],y) and (s>=0).all() and str(f['qsha'])==L['qsha']==M['qsha'] and str(f['model'])==M['model'] and n.min()>0
 d=np.stack(np.unravel_index(np.arange(49),(7,7)),1)-3;mu=m@d.astype(float)/n[:,None]
 r=np.sqrt(np.maximum(0,(m@(d*d).sum(1).astype(float))/n-(mu**2).sum(1))).round(7)
 by_source=defaultdict(list);ap=100*b['scores'][:,k,0].astype(float);hit=100.*((q>0)&(q<=32))
 for i,u in enumerate(s):by_source[u].append(i)
 data={'n':defaultdict(list),'r':defaultdict(list)};count=0
 for u,ix in by_source.items():
  assert len(set(y[ix]))==1 and len(set(q[ix]>0))==1
  for i,j in combinations(ix,2):
   count+=1;dr=round(r[j]-r[i],7);dn=n[j]-n[i]
   for name,dx,elig,binx in [('n',dn,abs(dr)<=.05,int(abs(dn))),('r',dr,dn==0,int(np.floor(abs(dr)*20+1e-8)))]:
    if abs(dx)<1e-6:continue
    sign=np.sign(dx);delta=(ap[j]-ap[i])*sign
    data[name][u,binx].append([float(elig),abs(dx),delta,(hit[j]-hit[i])*sign,abs(dx)*delta,dx*dx,1.])
 print('coverage',k+1,len(s),len(by_source),count)
 for name in data:
  for key in ('inclusive','exclusive'):calc(k,name,key,data[name])
table(A/'paired.csv',rows)
