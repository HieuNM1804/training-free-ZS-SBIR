"""Descriptive same word, same rank comparison. False matches can share source classes."""
from .role_gaprun_report import np,p,d,sha,summary
from .role_tailpeak_report import data

def report():
    for k in 'BN':
        y,_,q,ids,_,_=data(k,True);name='role_'+k.lower();r=np.load(d/(name+'minstream.npz'));u=np.load(d/(name+'tailword.npz'))
        assert r['ref']==u['ref']==sha(d/'native_support.npz') and r['code']==sha(p.with_name('role_bminstream.py')) and u['code']==sha(p.with_name('role_btailword.py'))
        I=u['idx'];H=r['h'].astype(float);P=u['prob'];t=ids[y];assert I.shape==P.shape==H.shape
        np.testing.assert_array_equal(I[:,:2],q)
        print(k)
        for low,high in [(11,32),(1,1),(2,10)]:
            ix,j=np.nonzero(I==t[:,None]);ok=(j>=low-1)&(j<high);ix=ix[ok];j=j[ok];vals=[];pairs=[]
            for a,b in zip(ix,j):
                f=np.where((I[:,b]==I[a,b])&(t!=I[a,b])&(y!=y[a]))[0]
                if not len(f):continue
                near=f[np.argmin(np.abs(P[f,b]-P[a,b]))]
                pairs.append((a,b,near))
                vals.append((y[a],H[a,b],H[f,b].mean(),H[near,b],abs(P[near,b]-P[a,b]),len(f)))
            v=np.array(vals);print(low,high,'eligible',len(ix),'matched',len(v),'mean',v.mean(0).round(6))
            for i in (2,3):
                diff=v[:,1]-v[:,i];classes=np.unique(v[:,0]);cm=np.array([diff[v[:,0]==c].mean() for c in classes]);print('true minus control',i,'nats',round(diff.mean(),5),'macro',round(cm.mean(),5),'positive',sum(cm>0),'/',len(cm))
            if low!=11:continue
            a,b,m=np.array(pairs).T
            assert (I[a,b]==I[m,b]).all() and (t[a]==I[a,b]).all() and (t[m]!=I[m,b]).all()
            def gap(z,l):return H[z,l]-(H[z,l-1]+H[z,l+1])/2
            diff=gap(a,b)-gap(m,b);classes=np.unique(y[a]);om=~np.isin(ix,a)
            print('unique controls',len(np.unique(m)),'matched local',round(gap(a,b).mean(),6),'excluded local',round(gap(ix[om],j[om]).mean(),6),'false local',round(gap(m,b).mean(),6))
            print('excess local',round(diff.mean(),6),'positive classes',sum(diff[y[a]==c].mean()>0 for c in classes),'/',len(classes))
            print('matched absolute log conf gap',np.quantile(abs(np.log(P[a,b])-np.log(P[m,b])),[.25,.5,.75]).round(4))
if __name__=='__main__':report()
