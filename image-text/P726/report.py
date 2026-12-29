from audit import *
from scipy.stats import rankdata
w=json.loads(Path('../P717/names.json').read_text());rows=[['split','sample','arm','map','change','low','high','wins','nc','rand_diff','rand_lo','rand_hi']];corr=[['split','modality','n','rho','lo','hi','tp_diff','fp_diff']];names=[['split','modality','word','dm','tp','fp','net']]
def rho(x,y):
 i=np.r_[np.arange(len(x))[None],np.random.default_rng(42).integers(len(x),size=(10000,len(x)))]
 def ranks(z):
  r=rankdata(z[i],axis=1);r-=r.mean(1,keepdims=True);return r/np.linalg.norm(r,axis=1,keepdims=True)
 a=(ranks(x)*ranks(y)).sum(1);return [a[0],*np.nanpercentile(a[1:],[2.5,97.5])]
for k in range(2):
 z=np.load(f'p726{k}.npz');y=z['y'];n=len(z['idx']);o=np.load(f'../P717/p717{k}.npz');f=np.load(f'../P720/p721{k}.npz');ap=z['ap'].astype('f8')*100
 assert np.array_equal(z['idx'],o['idx']) and np.array_equal(z['extra'],f['idx']) and np.array_equal(y,np.r_[o['y'],f['y']]);assert z['checks'].max()<5e-5 and str(z['bank'])==sha(Path('../P717/ids.npz'))
 err=abs(ap[:,:2]-100*np.vstack([o['scores'][:,0,3:5],f['ap'][:,:2]]));print('replay',err.mean(),err.max());assert err.mean()<.01
 for g,ix in [('pilot',slice(n)),('repeat',slice(n,None))]:
  a=ap[ix]
  for j,h in enumerate(z['names']):
   r=[k+1,g,h,a[:,j].mean(),*ci(a[:,j]-a[:,0],y[ix])[:5],*ci(a[:,j]-a[:,j+3 if j in [2,3,4]else 0],y[ix])[:3]];rows.append(r)
   if j<5:print(g,h,np.round([*r[3:7],*r[-3:]],3))
 c=[x.replace('_',' ')for x in z['classes']];i=np.array([j for j,x in enumerate(c) if x in w]);u=np.array([w.index(c[j])for j in i]);
 for dom in ('sketch','photo','fresh'):
  d=np.diff(z[dom],axis=-1)[:,:,0];s=z[dom+'n'];tp=d[i,u]/s[i];fp=(d.sum(0)[u]-d[i,u])/(s.sum()-s[i]);m=z['margin'][int(dom=='photo'),u];r=[k+1,dom,len(i),*rho(m,tp-fp),tp.mean(),fp.mean()];print(dom,np.round(r[3:],4));corr.append(r)
  for j,word in enumerate(u):names.append([k+1,dom,w[word],m[j],tp[j],fp[j],tp[j]-fp[j]])
table(A/'results.csv',rows);table(A/'predictions.csv',corr);table(A/'terms.csv',names)
