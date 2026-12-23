from .role_tailword_report import np,d,p,sha,summary,data


def report():
    for k in 'BN':
        tag='role_'+k.lower()+'weakcls';a=np.load(d/(tag+'.npz'));r=np.load(d/('role_'+k.lower()+'tailword.npz'))
        assert a['code']==sha(p.with_name('role_bweakcls.py')) and a['caller']==sha(p.with_name(tag+'.py'))
        assert a['ref']==r['ref']==sha(d/'native_support.npz') and a['ck']==r['ck'] and a['dev']==str(int(k=='N'))
        y,_,q,ids,_,_=data(k,True);A=r['ap'];I=a['idx'].astype(int);assert np.array_equal(I,r['idx'])
        i,j=np.nonzero(I==ids[y,None]);mask=(j>=10)&(j<32);i,j=i[mask],j[mask]
        def panel(tag,z):
            x=np.full(len(y),np.nan);x[i]=z;summary(y,tag,x)
        print(k,a['gpu'],len(i));start,pre,end=a['values'].astype(float)
        np.testing.assert_allclose(end[0],r['logit'],atol=2.e-5)
        for label,x in [('pre-block',start),('pre-MLP',pre),('attention',pre-start),('MLP',end-pre)]:
            for h in (-1,1):
                v=x[:,i,j];u=x[:,i,j+h];wins=(np.sign(v-u)+1)/2
                panel(label+str(h),wins[0]);panel('minus other',wins[0]-wins[1])
            pred=x[0,:,10:32].argmax(1)+10
            panel(label+' top',pred[i]==j)
            summary(y,label+' loss',A[:,0]-A[np.arange(len(y)),pred+1])


if __name__=='__main__':report()
