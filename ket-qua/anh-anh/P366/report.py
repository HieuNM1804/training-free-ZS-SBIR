from audit import *
from access import words
from itertools import permutations
from collections import Counter
vocab=words();terms=['largest_up','other_up','largest_down','other_down']
rows=[['ext','score','cut','term','dAP','lo','hi','positive','classes','gains','losses']];cls=[['ext','name','slice','n','delta',*terms,'up','count+','down','count-']];tok=[['ext','class','side','term','n','value','per_class']]
for k in range(2):
 m,y,x=read(A.parent/f'P350/residual350a/{k}');z=np.load(A/f'{k}.npz');ref=np.load(A.parent/f'P365/{k}.npz');assert np.array_equal(z['y'],y)
 assert np.array_equal(z['scores'][:,0][:,:,[0,15]],ref['scores'][:,:2][:,:,[0,5]])
 a=z['scores'].astype(float)*100;at=np.zeros((*a.shape[:3],4));ids=z['ids']
 for order in permutations(range(4)):
  b=0
  for j in order:
   at[...,j]+=(a[...,b+2**j]-a[...,b])/24;b+=2**j
 d=a[...,15]-a[...,0];assert np.max(abs(at.sum(3)-d))<1e-10
 for mode in (0,1):
  for cut in (0,1):
   for j,t in enumerate(terms+['total']):
    rows.append([k+1,['KD','raw'][mode],['all','200'][cut],t,*ci((at[:,:,:,j] if j<4 else d)[:,mode,cut],y)])
 for c in np.unique(y):
  idx=np.flatnonzero(y==c);name=m['names'][int(c)]
  for h,sel in enumerate((idx,idx[::2],idx[1::2])):
   tops=[v for j in (0,1) for u,n in Counter(ids[sel,j]).most_common(1) for v in (vocab[u],n)]
   cls.append([k+1,name,h,len(sel),d[sel,0,k].mean(),*at[sel,0,k].mean(0),*tops])
  for j in (0,1):
   for u,n in Counter(ids[idx,j]).most_common():
    amt=at[idx[ids[idx,j]==u],0,k,j*2].sum();tok.append([k+1,name,j,vocab[u],n,amt/n,amt/len(idx)])
for f,rr in [('terms',rows),('classes',cls),('tokens',tok)]:table(A/(f+'.csv'),rr)
