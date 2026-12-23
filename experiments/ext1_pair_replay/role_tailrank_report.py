"""Certified rank lower bounds from two panels of maxima."""
from .role_tailpeak_report import np,d,replay,data,summary

def lower(L,G,target):
    u=np.minimum.reduce([l[np.arange(len(target)),g[target]] for l,g in zip(L,G)])
    a=np.sort(np.concatenate(L,axis=1),axis=1)
    return 1+((a[:,1:]>u[:,None])&(a[:,1:]>a[:,:-1])).sum(1)

def check():
    rng=np.random.default_rng(42);x=rng.integers(-20,20,(2048,128));G=[rng.permutation(128)%16 for _ in range(2)]
    L=[np.stack([x[:,g==j].max(1) for j in range(16)],1) for g in G]
    for j in range(128):
        u=lower(L,G,np.full(len(x),j));assert (u<=1+(x>x[:,j,None]).sum(1)).all()
    print('262144 tied-logit bounds OK')

def mean(z):
    n=np.isfinite(z).sum(0);return np.where(n>0,np.nansum(z,0)/n.clip(min=1),np.nan)

def report():
    check()
    for k in 'BN':
        y,ok,q,ids,size,a=data(k,True);t=ids[y];seeds=(43,44)
        z=np.load(d/f'role_{k.lower()}writepredict.npz');G=[np.random.default_rng(j).permutation(size)%16 for j in seeds]
        L=[z[k+str(j)][:,:,0] for j in seeds];b=lower(L,G,t)
        for j in range(2):assert (lower(L,G,q[:,j])<=j+1).all()
        other=np.stack([lower([L[i]],[G[i]],t) for i in (1,0)])
        x=np.array(list(replay(k)));a=x[:,0];m=mean(a);null=mean(x[:,2]);summary(y,'all',m)
        print('base counts',ok.sum(),sum(ok&(b>10)))
        for j in [2,5,10,16]:
            v=np.where(b>j,m,np.nan);summary(y,'outside'+str(j),v);summary(y,'net',v-null)
        for key,mask in [('joint',b[None,:]>10),('other',other>10)]:
            rows=np.where(mask,a,np.nan)
            for j,row in enumerate(rows):summary(y,key+str(j),row)
            summary(y,key,mean(rows));summary(y,key+'-null',mean(rows)-null)
if __name__=='__main__':report()
