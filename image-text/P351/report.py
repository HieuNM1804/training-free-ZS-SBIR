from audit import *
rows=[['split','group','test','n','classes','true','control','delta','L','H','loo_min','loo_max']]
for k in (0,1):
 p=A.parent/f'P350/residual350a/{k}';m,y,x=read(p);z=np.load(A/f'{k}.npz');assert not z['err'].any() and np.array_equal(z['y'],y);r=z['r'].astype(int);w=z['w'];h=z['h'];a=z['a'];v=z['z'];i=np.arange(len(y));rank=r[i,y];ok=w[y]>=0
 assert np.array_equal(h[i,y],a[:,0]);f=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']];print('ranks delta',(abs(rank-f)[ok]).max());assert np.array_equal((rank>512)&ok,f>512)
 def report(name,m,z,t):
  if not m.sum():return
  e=(z-t)[m]*100;cls=y[m];loo=[e[cls!=j].mean() for j in np.unique(cls)];row=[k+1,group,name,len(cls),len(set(cls)),z[m].mean()*100,t[m].mean()*100,*ci(e,cls)[:3],min(loo),max(loo)];rows.append(row);print(group,name,len(cls),np.round(row[5:10],2))
 bins=np.floor(np.log2(r-1+1.e-4));other=np.full(len(y),np.nan)
 for j in np.flatnonzero(ok):
  c=y[j];l=(y!=c)&(bins[:,c]==bins[j,c]);
  if l.any():other[j]=h[l,c].mean()
 auc=((v[:,:,:1]>v[:,:,1:])+.5*(v[:,:,:1]==v[:,:,1:])).mean(2)
 for group,mask in [('miss',ok&(rank>32)),('deep',ok&(rank>512)),('verydeep',ok&(rank>2048))]:
  report('neighbours',mask,a[:,0],a[:,1:].mean(1));report('word_matched',mask&np.isfinite(other),a[:,0],other)
  for j,name in enumerate(['normalized','raw','two_sided','loss']):report(name,mask,auc[:,j],np.full(len(y),.5))
  for j in [1,2]:report('normalized_vs_'+str(j),mask,auc[:,0],auc[:,j])
 print('sizes',k,v.shape,rank.min(),rank.max(),sum(~ok))
table(A/'contrast.csv',rows)
