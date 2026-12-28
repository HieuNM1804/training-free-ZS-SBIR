from pathlib import Path
import numpy as np,hashlib,json
D=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
files=sorted((D/'segments').glob('*/*.npz'));rows=[]
for f in files:
 m=read(f.with_suffix('.json'));assert hashlib.sha256(f.read_bytes()).hexdigest()==m['sha']
 with np.load(f)as z:rows.append((z['sketches'],z['class_ids'],z['pair_changes'],z['ap_all']))
s,y,c,a=[np.concatenate(v)for v in zip(*rows)];assert len(set(s))==len(y)
full=(D/'decision.json').exists();assert not full or (len(s)==14179 and len(files)==142)
B,R,Q,P=map(m['modes'].index,['Best202','RealOrder','QProfile','PProfile'])
def counts(i,j):
 if [i,j] not in m['pairs']:return c[:,m['pairs'].index([j,i])][:,[1,0,5,4]].T
 return c[:,m['pairs'].index([i,j])][:,[0,1,4,5]].T
def bounds(ea,ej,bad,bb,n0,t):
 # Split B-correct comparisons by whether R is correct. Bound the number of A/J failures in each stratum.
 la=np.maximum(np.maximum(0,ea-n0),bad-t);ua=np.minimum(ea,bad)
 lj=np.maximum(np.maximum(0,ej-n0),bb-t);uj=np.minimum(ej,bb)
 assert np.all(la<=ua) and np.all(lj<=uj)
 lower=np.maximum.reduce([ea-ej,la-uj,(ea-ua)-(ej-lj),np.zeros_like(ea)])
 common=np.maximum(0,ea-ua+ej-uj-n0)
 assert (lower+common<=ea).all() and (common<=ej).all()
 return lower,common

def measure(A,J):
 # A=P interchanges the sketch profile. J=Q interchanges the photo profile.
 ea,fa,enter,leave=counts(B,A);ej,fj,en,le=counts(B,J)
 good,bad,x1,x2=counts(A,R);gg,bb,z1,z2=counts(J,R);n0,t,u,v=counts(B,R)
 assert np.all(ea-fa+good-bad==n0-t) and np.all(ej-fj+gg-bb==n0-t)
 lower,common=bounds(ea,ej,bad,bb,n0,t)
 top,both=bounds(enter,en,x2,z2,u,v)
 for z in [0,1,9]:
  assert z not in [A,J,B]
  _,x,_,l=counts(A,z);_,xx,_,ll=counts(J,z);k,h,kk,hh=counts(B,z)
  u1,v1=bounds(ea,ej,x,xx,k,h);u2,v2=bounds(enter,en,l,ll,kk,hh)
  lower=np.maximum(lower,u1);common=np.maximum(common,v1)
  top=np.maximum(top,u2);both=np.maximum(both,v2)
 assert (lower+common<=ea).all() and (top+both<=enter).all()
 recovered=np.maximum.reduce([ea-n0,bad-t,np.zeros_like(ea)])
 back=np.maximum.reduce([enter-u,x2-v,np.zeros_like(ea)])
 assert np.all(recovered<=np.minimum(ea,bad)) and np.all(back<=np.minimum(enter,x2))
 return dict(recovered_min=recovered,back_min=back,harmed=ea,harmed_other_side=ej,exclusive_min=lower,common_min=common,displaced=enter,only_displaced_min=top,common_displaced_min=both)

def verify():
 from itertools import product
 b,a,j,r=np.array(list(product((0,1),repeat=4))).T
 for w in (np.eye(16,dtype=int),np.random.default_rng(42).integers(0,50,(20000,16))):
  count=lambda x,y:w@(x*(1-y))
  ex,co=bounds(count(b,a),count(b,j),count(r,a),count(r,j),count(b,r),count(r,b))
  recovery=np.maximum.reduce([count(b,a)-count(b,r),count(r,a)-count(r,b),np.zeros(len(w))])
  assert np.all(recovery<=w@(b*(1-a)*r))
  assert np.all(ex<=w@(b*(1-a)*j)) and np.all(co<=w@(b*(1-a)*(1-j)))
verify()

def summarize(mask):
 y0=y[mask];labels,cids=np.unique(y0,return_inverse=True);k=len(labels)
 W=np.random.default_rng(42).multinomial(k,np.full(k,1/k),size=10000)
 def ratio(num,den):
  t,u=[np.bincount(cids,weights=v[mask]) for v in [num,den]]
  assert np.all(u>0);p=(W@t)/(W@u)
  return [int(t.sum()),int(u.sum()),float(t.sum()/u.sum()),*np.quantile(p,[.025,.975]).tolist()]
 out={}
 for name,A,J in [('sketch',P,Q),('photo',Q,P)]:
  z=measure(A,J);out[name]={k:ratio(z[k],z[den]) for k,den in [('recovered_min','harmed'),('back_min','displaced'),('exclusive_min','harmed'),('common_min','harmed'),('only_displaced_min','displaced'),('common_displaced_min','displaced')]}
 return dict(n=len(y0),classes=labels.tolist(),**out)
if full:
 out={lab:summarize(mask) for lab,mask in [('all',y>=0),('last17',y>=8)]}
 (D/'paired-errors.json').write_text(json.dumps(out,indent=2),'utf8');print(out)
else:
 mask=y<8;print('exploratory first eight only',summarize(mask))
