from audit import *
rows=[['ext','group','n','dd','log','best','p200DD','p200Log','delta','lo','hi']];corr=[['ext','set','n','r','lo','hi']];checks=[]
for k in range(2):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P376/{k}.npz');z=np.load(A.parent/f'P523/terms{k}.npz');y=a['y'];v=a['scores'].astype(float);assert all(np.array_equal(a[f],z[f]) for f in ('y','qsha','psha')) and np.array_equal(y,b['y']) and np.isfinite(v).all();err=100*abs(v[:,0,0]-b['scores'][:,k,0]);checks.append([err.mean(),err.max()]);assert err.mean()<.01
 x=v[:,1:,0]*100;d=x[:,1]-x[:,0];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];ix=z['idx'];s=z['src'][ix];u=z['v'];delta=u[:,0]-u[:,1]
 for tag,m in [('all',y>=0),('first',r==1),('2-32',(r>1)&(r<=32)),('33-512',(r>32)&(r<=512)),('deep',r>512),('absent',r<1)]:
  rows.append([k+1,tag,m.sum(),*x[m].mean(0),x[m].max(1).mean(),*(100*v[m,1:,1].mean(0)),*ci(d[m],y[m])[:3]])
 for tag in ('all','within'):
  g,h=delta,d[ix];c=y[ix]
  if tag=='within':
   g,h=[a-np.bincount(s,a)[s]/np.bincount(s)[s]for a in [g,h]];keep=np.bincount(s)[s]>1;g,h,c=g[keep],h[keep],c[keep]
  _,i=np.unique(c,return_inverse=True);N=i.max()+1;m=np.array([np.bincount(i,t) for t in [np.ones(len(i)),g,h,g*g,h*h,g*h]]);n,p,q,r1,r2,pq=m[:,np.random.default_rng(42).integers(N,size=(10000,N))].sum(2);rho=(n*pq-p*q)/np.sqrt((n*r1-p*p)*(n*r2-q*q));corr.append([k+1,tag,len(g),np.corrcoef(g,h)[0,1],*np.percentile(rho,[2.5,97.5])]);print(corr[-1])
table(A/'scores.csv',rows);table(A/'corr.csv',corr);(A/'checks.json').write_text(json.dumps(checks));print(checks)
