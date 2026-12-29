from audit import *
rows=[['ext','arm','control','AP','delta','lo','hi','wins','classes','up','down','P200']];g=[]
for k in range(2):
 z=np.load(A/f'p706{k}.npz');p=np.load(A/f'p705{k}.npz');o=np.load(A/f'p698{k}.npz');y=z['y'];w=p['w'].astype(int);v=z['v'];a=v[:,0].astype(float)*100;i=np.arange(len(y));rank=np.zeros(len(y),int)
 for c in np.unique(y):
  m=y==c;rank[m]=np.bincount(w[m].flatten(),minlength=32875)[w[m]].argmax(1)
 err=abs(v[:,0,:2]-np.c_[o['v'][:,0],p['v'][i,rank]]).max(0);print('replay',err,'KD',z['checks']);assert err.max()<2e-5 and max(z['checks'])<2e-5 and np.isfinite(v).all()
 for b in (p,o):assert np.array_equal(b['y'],y) and np.array_equal(b['idx'],z['idx'])
 names=['DD','single','marginal','joint','shuffled','expected','uniform']
 for j,h in [(0,0),(1,0),(2,0),(3,0),(4,0),(5,0),(6,0),(3,1),(3,2),(3,4),(3,5)]:
  r=[k+1,names[j],names[h],a[:,j].mean(),*ci(a[:,j]-a[:,h],y),v[:,1,j].mean()*100];rows.append(r);print(*r[:3],np.round(r[3:7],4))
  if j==3 and h in (0,4,5):g.append(r[5]>0 and (h!=0 or r[4]>=1.5))
print('gate',g);table(A/'results706.csv',rows)
