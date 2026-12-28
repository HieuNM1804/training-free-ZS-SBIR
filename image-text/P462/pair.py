from audit import *
# Exact ordered assignment, no sampling of competitors or names.
def credit(t,*others):
 best=np.array(t,copy=True);cnt=np.ones_like(t,np.uint8)
 for o in others:
  cnt=cnt+(o==t);best=np.maximum(best,o)
 return (t==best)/cnt

def evaluate(q,y,w,named,src,correct):
 n=len(y); C=q.shape[1];ok=named[y]&named[w];ii=np.arange(n);cls=np.arange(C)
 out=np.full((n,2,8),np.nan);counts=np.zeros((n,2),int);anchor=np.zeros(n,bool)
 groups={}
 for c in np.unique(w[ok]):
  ix=ii[ok&(w==c)];groups[c]=ix
  for a in np.unique(y[ix]):
   i=ix[y[ix]==a]
   if len(i)<len(ix) and len(np.unique(src[i]))>1:anchor[i]=True
 freq=np.bincount(w[anchor],minlength=C)
 for c,ix in groups.items():
  for i in ix[anchor[ix]]:
   a=y[i];j=ix[y[ix]!=a];b=y[j];P=q[i];R=q[j];h=R[np.arange(len(j)),b,None];l=P[b,None];u=P[a]*h;v=l*R[:,a,None]
   z=credit(u,v,P[a]*R,P*h,l*R,P*R[:,a,None]);one=credit(P[a],l,P)
   mask=named&(cls!=a)&(cls!=c)&(cls!=b[:,None]);f=mask*freq
   def mean(X,M):return (X*M).sum(1)/M.sum(1)
   freq_win=mean(z,f) if np.all(f.sum(1)>0) else np.full(len(j),np.nan)
   x=np.stack((credit(u,v)[:,0],z[:,c],mean(z,mask),freq_win,one[:,c],mean(one,mask),np.full(len(j),P[c]>P[a]),credit(P[a],l)[:,0]),1)
   out[i,0]=x.mean(0);counts[i,0]=len(j)
   t=correct[j]
   if correct[i] and t.any():out[i,1]=x[t].mean(0);counts[i,1]=t.sum()
 return 100*out,counts
