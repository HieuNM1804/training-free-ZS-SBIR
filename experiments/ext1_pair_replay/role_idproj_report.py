"""Decompose the cross-reader centered Gram traces without sampling pairs."""
from .role_readspread_report import d,np,W

def project(s,a,b,A):
    # Off-diagonal weights of centered projector, normalized by group DOF.
    j=s[a];n=np.bincount(s);f=np.zeros(len(a));null=np.zeros_like(f)
    for i in np.unique(j):
        m=n[i];r=np.flatnonzero(s==i);v=A[r];v=v-v.mean(0);U,h,_=np.linalg.svd(v,full_matrices=False);k=sum(h>1.e-10)
        P=U[:,:k]@U[:,:k].T;sel=slice(*np.searchsorted(j,[i,i+1]));ii,jj=np.searchsorted(r,a[sel]),np.searchsorted(r,b[sel])
        assert np.max(abs(P.sum(1)))<1.e-7 and len(ii)==m*(m-1)//2
        f[sel]=-2*P[ii,jj]/(m-1);null[sel]=k/(m-1)
    return f,null

def main():
    r=np.load(d/'native_support.npz');s=r['s'];g=r['g'];l=np.load(d/'role_nidloss.npz');a,b=l['a'],l['b'];j=s[a];ap={};n={}
    assert np.all(j==s[b]) and np.all(np.diff(j)>=0)
    for k in 'BWN':
        key='role_'+('n' if k=='N' else 'b');ap[k]=np.load(d/(key+'idloss.npz'))[k];n[k]=np.load(d/(key+'idnorm.npz'))[k]
    ids,ix,cnt=np.unique(j,return_index=True,return_counts=True);c=g[ids];full=1/np.repeat(cnt,cnt)
    for x,y,h in ['BNW','BWN','WNB']:
        u=l[x+y+'same'];z=(u[a]+u[b])/2-l[x+y+'diff'];T=np.stack([z,n[x],n[y]],1)
        def agg(w):
            v=np.add.reduceat(T*w[:,None,None],ix,axis=0)
            assert v[:,1:].min()>-1.e-7 and np.min(v[:,1]*v[:,2]-v[:,0]**2)>-1.e-7
            ac=np.stack([v[c==i].sum(0) for i in range(25)])
            out=(W@ac.reshape(25,-1)).reshape(-1,3,3);return out
        total=agg(full)
        for name,A in [('other',ap[h][:,None]),('both',np.stack([ap[x],ap[y]],1))]:
            f,null=project(s,a,b,A);par=agg(f);res=agg(full-f);ctrl=agg(full*null)
            np.testing.assert_allclose(par+res,total,atol=1e-9,rtol=0)
            print(x+y,name,'pos neg class neg-pos [low high]')
            for label,v in [('all',total),('parallel',par),('residual',res),('null',ctrl),('null residual',total-ctrl)]:
                assert np.all(v[:,1:]>0)
                coss=100*v[:,0]/np.sqrt(v[:,1]*v[:,2]);zeta=coss[:,1]-coss[:,0]
                print(label,np.round(np.r_[coss[0],zeta[0],np.quantile(zeta[1:],[.025,.975])],4))
            print('fraction of cross trace',np.round(100*par[0,0]/total[0,0],4))
if __name__=='__main__':main()
