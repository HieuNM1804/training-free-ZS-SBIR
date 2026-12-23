"""Photo normalization after identical query omissions, Ext-1 only."""
from .role_tailrank_report import np,d,data,summary,lower

def rows(k):
    key='B' if k=='W' else 'N'
    y,_,_,ids,n,a=data(key,True);c=ids[y];i=np.arange(len(y))
    w=np.load(d/f'role_{key.lower()}writepredict.npz');L=[];G=[];out=[];pre=[]
    for seed in (43,44):
        g=np.random.default_rng(seed).permutation(n)%16;G.append(g)
        h=g[c];count=np.bincount(g);m=count[h,None]==count;m[i,h]=False
        x=a[k+str(seed)];f=x[:,0];u,v=np.split(x[:,1:],2,axis=1)
        t=u[i,h];p=v[i,h];b=(u*m).sum(1)/m.sum(1);z=(v*m).sum(1)/m.sum(1)
        vec=np.stack([b-t,z-p,(p-t)-(z-b),p-t,z-b,p-f,z-f]);out.append(vec)
        np.testing.assert_allclose(vec[0],vec[1]+vec[2],atol=1e-14)
        L.append(w[k+str(seed)][:,:,0]);pre.append(w[key+str(seed)][:,:,0])
    return y,c>=0,(c>=0)&(lower(L,G,c)>10),lower(pre,G,c)>10,np.array(out)

def report():
    y,a,b,l,A=rows('W');z,c,e,_,B=rows('N');np.testing.assert_array_equal(y,z)
    for name,mask,x in [('W',a,A),('N',c,B),('BW10',b&l,A),('W10',b,A),('N10',e,B),('WNW',b&e,A),('WNN',b&e,B),('shared',a&c,A-B),('both',b&e,A-B)]:
        for key,v in zip(['U','V','mass','tVU','cVU','tVF','cVF'],x.mean(0)):
            summary(y,name+' '+key,np.where(mask,v,np.nan))
        for seed in range(2):summary(y,name+' '+str(43+seed),np.where(mask,x[seed,2],np.nan))
        print('loo',np.round(np.quantile([x[:,2,mask&(y!=i)].mean()*100 for i in np.unique(y[mask])],[0,1]),5))
if __name__=='__main__':report()
