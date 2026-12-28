from audit import *
def shared_threshold(ii,loc,sg,margin,weight,groups,idx,start,ct):
 # Strict inequalities. Sweep the cut after every distinct margin including both extremes.
 value=0.;direct=0.;pair0=0.;dec0=0.;mass=0.;brute=0
 for g in groups:
  r=idx[start[g]:start[g]+ct[g]];score=margin[r];labels=sg[r];a=1./weight[ii[r]]
  unique,bin=np.unique(score,return_inverse=True);pos=labels>0;neg=~pos
  def pref(arr):return np.r_[0.,np.bincount(bin,weights=arr,minlength=len(unique)).cumsum()]
  wp=pref(a*pos);wn=pref(a*neg);np1=pref(pos);nn1=pref(neg)
  pairs=(wp[-1]-wp)*nn1+(np1[-1]-np1)*wn
  decisions=(wp[-1]-wp)*nn1[-1]+wn*np1[-1]
  tot=wp[-1]*nn1[-1]+wn[-1]*np1[-1];mass+=tot
  if brute<60 and len(r)<80:
   test=[]
   for j in range(len(unique)+1):
    okp=pos&(bin>=j);okn=neg&(bin<j)
    test.append([(a[okp,None]+a[None,okn]).sum(),a[okp].sum()*neg.sum()+a[okn].sum()*pos.sum()])
   assert np.allclose(test,np.stack([pairs,decisions],1));brute+=1
  value+=pairs.max();direct+=decisions.max()
  p=pos&(score>1);q=neg&(score<1)
  pair0+=a[p].sum()*q.sum()+a[q].sum()*p.sum();dec0+=a[p].sum()*neg.sum()+a[q].sum()*pos.sum()
 assert np.isclose(mass,(weight>0).sum());return np.array([value,direct,pair0,dec0])*100/mass,brute
