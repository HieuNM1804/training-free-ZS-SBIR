from pathlib import Path
import numpy as np,hashlib,json

def metrics5(a,x,y):
    n=len(y);i,j=np.triu_indices(5,1);old=a[:,1:6];new=a[:,16:].reshape(n,10,2)
    fp=a[:,0,None];movedfp=a[:,6:16];sg=np.sign(old[:,i]-old[:,j])
    primary=(old[:,i]>fp)!=(old[:,j]>fp)
    same=np.where(sg>0,new[:,:,0],new[:,:,1]);moved=np.where(sg>0,new[:,:,1],new[:,:,0])
    ink=x[:,:,3];lo=np.minimum(ink[:,i],ink[:,j]);hi=np.maximum(ink[:,i],ink[:,j])
    pen=(lo>=.001)&(hi<=lo*2)
    u,lab=np.unique(y,return_inverse=True);k=len(u);lab=lab.ravel()
    w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000)
    out=dict(n=n,k=k,fp=fp.mean(),swapped=movedfp.mean(),best5=old.max(1).mean())
    for key,mask in [('primary',primary),('matched',primary&pen),('all_diff',sg!=0)]:
        num=mask.sum(1);ok=num>0;den=w@np.bincount(lab[ok],minlength=k)
        def per(z):return ((mask*z).sum(1)/np.maximum(1,num))[ok]
        def ci(d):
            sums=np.bincount(lab[ok],weights=d,minlength=k);ci=np.quantile((w@sums)/den,[.025,.975]);return [d.mean(),*ci]
        def prob(z):return per(.5+.5*np.sign(z))
        def auc(key):return prob((x[:,i,key]-x[:,j,key])*sg)
        follow=prob(moved-same)
        part=dict(queries=int(ok.sum()),pairs=int(mask.sum()),follow=ci(follow),gap=ci(per(moved-same)),stay_win=ci(per(same>movedfp)),move_win=ci(per(moved>movedfp)),tie=per(moved==same).mean())
        if key=='primary':
            part['auc']={name:ci(auc(t)) for t,name in [(1,'att'),(2,'cos'),(4,'stay'),(5,'move')]}
            part['paired']={name:ci(auc(t)-auc(q)) for t,name0 in [(4,'stay'),(5,'move')] for q,name1 in [(1,'att'),(2,'cos')] for name in [name0+'_'+name1]}
        out[key]=part
    return out
