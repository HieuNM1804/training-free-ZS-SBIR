from audit import *
rows=[['ext','input','depth','contrast','lo','hi','nq','weight','coverage']];passed=True
for k in range(2):
 z=np.load(A/f'd661{k}.npz');p=np.load(A.parent/'P643'/f'd657{k}.npz');x=z['v'];y=z['y'];old=p['v'];print('check',k,x.shape,z['refcorr'][1,2]);assert np.isfinite(x).all() and all(np.array_equal(z[t],p[t]) for t in ['y','idx'])
 assert np.max(abs(x[:,:,:2]-old[:,:,:2]))<2e-5 and np.max(abs(x[:,:,2]-x[:,:,3]-old[:,:,5:].sum(2)))<1e-9
 _,j=np.unique(y,return_inverse=True);n=j.max()+1;b=np.random.default_rng(42).integers(n,size=(10000,n));good=x[:,:,2];bad=x[:,:,3];w=np.minimum(good,bad);den=np.stack([np.bincount(j,a)for a in w.T]);D=den[:,b].sum(2);assert D.min()>0
 for i,lab in enumerate(['raw','raw0','raw1','center','center0','center1']):
  diff=x[:,:,4+i]/np.maximum(bad,1e-30)-x[:,:,10+i]/np.maximum(good,1e-30)
  num=np.stack([np.bincount(j,a) for a in (w*diff).T]);pt=num.sum(1)/den.sum(1);bt=num[:,b].sum(2)/D
  for h,depth in enumerate(['all','200','early_minus_all']):
   m=pt[h] if h<2 else pt[1]-pt[0];t0=bt[h] if h<2 else bt[1]-bt[0];lo,hi=np.percentile(t0,[2.5,97.5]);r=[k+1,lab,depth,m,lo,hi,*([int((w[:,h]>0).sum()),w[:,h].sum(),w[:,h].sum()/bad[:,h].sum()] if h<2 else ['','',''])];rows.append(r)
   if lab=='center' or (lab in ['center0','center1'] and h==1):print(*r[:3],np.round(r[3:6],5),r[6:])
   if lab=='center' and h in [1,2]:passed &= lo>0
   if lab in ['center0','center1'] and h==1:passed &= m>0
table(A/'results661.csv',rows);print('gate',passed)
