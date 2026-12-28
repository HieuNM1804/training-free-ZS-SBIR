from audit import *
P=A.parent
rows=[['ext','group','pairs','words','queries','dd_classes','delta','lo','hi','loo_min','loo_max','adj','adjlo','adjhi','equal_words','equal_words_adj']]
for k in range(2):
 d=P/f'P350/residual350a/{k}';m,y,X=read(d);s=np.array(m['indices']);n=len(y)
 T=np.concatenate([np.load(d/f)['tokens'] for f,h in json.loads((d/'checksums.json').read_text())]);v,b=[np.load(P/f'P{i}/{k}.npz') for i in (302,376)]
 w=b['w'][s];rank=b['ranks'][s];ap=v['ap'].astype(float).mean(0)*100;C=ap.shape[1];mu=ap.mean(0)
 assert np.array_equal(y,b['y'][s]) and np.array_equal(y,v['y'][s]);keys=[]
 for i,t in enumerate(T):
  ids,j,c=np.unique(t[1:].T.ravel(),return_counts=True,return_index=True);ok=(ids!=w[i])&~np.isin(ids,t[0]);keys.append(np.column_stack([ids[ok]*32+j[ok]//22,c[ok]>1,np.full(ok.sum(),i)]))
 key,side,ix=np.vstack(keys).T
 for tag,mask in [('miss32',(rank>32).all(1)),('deep',(rank>512).all(1)),('all',np.ones(n,bool))]:
  h=mask[ix];a,b=[np.flatnonzero(h&(side==s0)) for s0 in (1,0)];b=b[np.argsort(key[b])];L,R=[np.searchsorted(key[b],key[a],side=mode) for mode in ('left','right')]
  m0=R-L;ii=np.repeat(a,m0);jj=b[np.repeat(L-m0.cumsum()+m0,m0)+np.arange(m0.sum())];assert np.array_equal(key[ii],key[jj]);ok=y[ix[ii]]!=y[ix[jj]];ii,jj=ii[ok],jj[ok];w0=key[ii]//32;i=y[ix[ii]];j=y[ix[jj]]
  a0=ap[w0,i]-ap[w0,j];a1=a0-mu[i]+mu[j];pairs=i*C+j
  def agg(x):return np.bincount(pairs,weights=x,minlength=C*C).reshape(C,C)
  M=agg(np.ones(len(i)));I=np.eye(C);rng=np.random.default_rng(42);W=rng.multinomial(C,np.ones(C)/C,size=10000).astype(float)
  def evaluate(U,x):return ((U@agg(x))*U).sum(1)/((U@M)*U).sum(1)
  def stats(x):return [x.mean(),*np.percentile(evaluate(W,x),[2.5,97.5])]
  loo=evaluate(1-I,a0)
  def words(x):
   word,nid,freq=np.unique(w0,return_inverse=True,return_counts=True)
   return (np.bincount(nid,weights=x)/freq).mean()
  row=[k+1,tag,len(i),len(np.unique(w0)),len(np.unique(np.r_[ix[ii],ix[jj]])),len(np.unique(np.r_[i,j])),*stats(a0),loo.min(),loo.max(),*stats(a1),words(a0),words(a1)];rows.append(row);print(*row[:6],np.round(row[6:],4))
  assert np.all(np.isfinite(row[6:])) and np.array_equal(key[ii],key[jj]) and (side[ii]==1).all() and (side[jj]==0).all()
table(A/'word.csv',rows)
