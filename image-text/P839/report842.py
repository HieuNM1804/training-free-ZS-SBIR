from vocab import *
from collections import defaultdict
R=[['split','group','n','matched','pairs','classes','measure','avg','lo','hi','pos_cls']]
def block(w,near):
 m=np.zeros(len(near),bool)
 if w<0:return m
 m[w]=True
 while True:
  prev=m.copy();m[near[prev]]=True;m|=prev[near]
  if np.array_equal(prev,m):break
 return m|np.array([words[w] in v for v in words])
def load(k):
 q,l,s,g=[read(p,f'{k}.npz') for p in [301,302,376,437]];n=len(q['y']);y=q['y'];t=q['h'];w=q['w'][y];r=s['ranks'][:,0]
 assert n==[14179,12694][k] and np.array_equal(w,s['w']) and all(np.array_equal(y,a['y'])for a in [l,s,g]);assert np.array_equal((t==w[:,None]).any(1),(r>0)&(r<=32))
 a=l['ap'][:,t,y[:,None]].astype(float)*100;x=l['x'].astype(float)*100
 assert np.allclose(np.take_along_axis(a[::-1],a.argmax(2)[:,:,None],axis=2)[:,:,0],x[:,:,3],atol=1e-4)
 mask=np.stack([block(int(j),g['near'])for j in q['w']]);keep=~mask[y[:,None],t];keep[:,0]=False
 assert keep.sum(1).min()>0
 metric=(a*keep[None]).sum(2)/keep.sum(1)
 assert np.allclose(x[:,:,1],a[::-1,:,0],rtol=0,atol=1.e-4)
 assert np.allclose(x[:,:,2],a[::-1].max(2),rtol=0,atol=1.e-4)
 # P302 stores DD[1-side]. Return DD in the same order as a, then flip for evaluation.
 return t,y,r,x[::-1,:,0],metric,keep,a
def pairs(t,y,r):
 groups=defaultdict(list)
 for i in range(len(y)):
  bucket=-1 if r[i]==0 else int(r[i]-1).bit_length()
  groups[int(y[i]),int(t[i,0]),bucket].append(i)
 lists=[]
 for a in groups.values():
  if len(a)<2:continue
  i,j=np.triu_indices(len(a),1);a=np.array(a);lists.append(np.stack([a[i],a[j],np.full(len(i),len(a)-1)]))
 i,j,d=np.concatenate(lists,axis=1);return i,j,2/d

def run(k):
 t,y,r,dd,metric,keep,a=load(k);n=int(y.max())+1;ix=np.random.default_rng(42).integers(n,size=(10000,n));i,j,h=pairs(t,y,r);assert np.array_equal(y[i],y[j]) and np.array_equal(t[i,0],t[j,0]);delta=dd[::-1,i]-dd[::-1,j];pred=np.sign(metric[:,i]-metric[:,j]);label=np.sign(r[j]-r[i]);gain=lambda z:(delta*z).mean(0);g=gain(pred);c=gain(label)
 for group,sel in [('miss',r>32),('hit',(r>0)&(r<=32)),('absent',r==0)]:
  m=sel[i];assert np.array_equal(m,sel[j]);den=np.bincount(y[i],h*m,minlength=n);db=den[ix].sum(1);nm=int(np.unique(np.r_[i[m],j[m]]).size);assert abs(h[m].sum()-nm)<1e-5
  for tag,x in dict(context=g,name=c,advantage=g-c,upper=np.abs(delta).mean(0),same=100*((delta*pred)>0).mean(0)).items():
   num=np.bincount(y[i],h*m*x,minlength=n);nb=num[ix].sum(1);ci=np.percentile(nb[db>0]/db[db>0],[2.5,97.5]);v=[k+1,group,int(sel.sum()),nm,int(m.sum()),int((den>0).sum()),tag,num.sum()/nm,*ci,int((num>0).sum())];R.append(v);print(*v[:7],np.round(v[7:],4))
if __name__=='__main__':
 for k in (0,1):run(k)
 with open('matched842.csv','w',newline='')as f:csv.writer(f).writerows(R)
