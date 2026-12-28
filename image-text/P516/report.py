from audit import *
rows=[['ext','group','n','dd','rmcommon','rmfirst','top32','private','rmcommon-DD','low','high','rmcommon-rmfirst','low','high']]
for k in (0,1):
 p=A/f'terms{k}.npz';a=np.load(p);b=np.load(A.parent/f'P301/{k}.npz');g=np.load(A.parent/f'P376/{k}.npz');idx=a['idx'];y=a['y'];h=a['h'];s=a['scores'][:,:,k].astype(float)*100
 assert np.array_equal(y,b['y'][idx]) and np.array_equal(h,b['h'][idx]) and np.array_equal(h[::2,0],h[1::2,0]) and np.array_equal(a['psha'],g['psha']);assert len(np.unique(idx))==len(idx)
 err=abs(s[:,0]-100*g['scores'][idx,k,0].astype(float));print('DD diff',err.mean(),err.max(),(a['mass']==0).sum(0));assert err.mean()<.005
 same=y==y[np.arange(len(y))^1];hit=h[:,0]==a['w'];w=a['w'];other=w[np.arange(len(y))^1]
 for tag,mask in [('all',y>=0),('same',same),('different',~same),('correct',hit),('wrong',(w>=0)&~hit),('absent',w<0),('both_nonliteral',~same&~hit&(other!=h[:,0]))]:
  t=s[mask];l=y[mask];z=[k+1,tag,len(t),*t.mean(0),*ci(t[:,1]-t[:,0],l)[:3],*ci(t[:,1]-t[:,2],l)[:3]];print(*z[:3],np.round(z[3:],3));rows.append(z)
table(A/'effects.csv',rows)
