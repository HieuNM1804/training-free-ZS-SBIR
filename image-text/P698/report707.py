from audit import *
names=['DD','single','count','joint','shuffle_joint','balanced','balanced_pairs','m2','balanced_random','balanced_pairs_random','m2_random']
rows=[['ext','arm','control','AP','delta','lo','hi','wins','classes','up','down','P200']];passed=[]
for k in range(2):
 z=np.load(A/f'p707{k}.npz');p=np.load(A/f'p706{k}.npz');v=z['v'];y=z['y'];a=v[:,0].astype(float)*100
 err=abs(v[:,:,:5]-p['v'][:,:,:5]).max((0,1));print(k,'replay',err,'KD',z['checks']);assert err.max()<2e-5 and max(z['checks'])<2e-5 and np.isfinite(v).all() and np.array_equal(y,p['y']) and np.array_equal(z['idx'],p['idx'])
 for j,h in [(5,0),(5,2),(5,3),(5,8),(5,6),(6,3),(6,7),(6,9),(7,2),(7,10),(8,2)]:
  r=[k+1,names[j],names[h],a[:,j].mean(),*ci(a[:,j]-a[:,h],y),v[:,1,j].mean()*100];rows.append(r);print(*r[:3],np.round(r[3:7],5))
  if j==5 and h in (0,2,8):passed.append(r[5]>0 and (h!=0 or r[4]>=1.5))
print('gate',passed);table(A/'results707.csv',rows)
