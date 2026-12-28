"""Evaluator only. Input: direct, LL, SL, LS, SS; each origin, plus and minus."""
import numpy as np

def partition(scores,positive,eps=0.):
 v=np.asarray(scores,dtype=np.float64);y=np.asarray(positive)
 if v.shape!=(5,3,len(y)) or y.ndim!=1 or y.dtype!=bool or not np.isfinite(v).all() or eps<0:raise ValueError('shape')
 # 3 bits: LL,SL,LS correct across three views. Direction 0 damage; 1 repair.
 h=np.zeros((2,8),np.int64);ties=np.zeros(2,np.int64);a=v[:,:,y];b=v[:,:,~y]
 for i in range(0,a.shape[2],32):
  d=a[:,:,i:i+32,None]-b[:,:,None,:]
  for j,s in enumerate([1,-1]):
   x=s*d
   mask=(x[0]>eps).all(0)&(x[4,0]>eps)&(x[4,1:]< -eps).all(0)
   ok=(abs(x[1:4])>eps).all((0,1));ties[j]+=(mask&~ok).sum()
   code=sum((1<<t)*(x[t+1]>eps).all(0) for t in range(3))
   h[j]+=np.bincount(code[mask&ok],minlength=8)
 return h,ties

if __name__=='__main__':
 from controlled84 import fixture,heads
 for joint,bit in [(False,5),(True,7)]:
  x=heads(*fixture(joint,32875));x[1]/=400;x[2:4]/=20;x=(x.astype('f')+1)*.5
  y=np.array([True,False]);hist,t=partition(x,y);assert hist[0,bit]==hist.sum()==1 and not t.any()
  assert partition(x[:,:,::-1],y[::-1])[0][0,bit]==1
  assert partition(x,~y)[0][1,bit]==1
  x[1,1]=0;hist,t=partition(x,y);assert not hist.any() and t[0]==1
 print('both mechanisms, reversed relevance, reordered gallery and ties passed')
