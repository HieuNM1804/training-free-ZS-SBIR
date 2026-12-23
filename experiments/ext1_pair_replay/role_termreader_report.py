from .role_tailword_report import np,p,d,data,sha,summary


def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']]
    ids=data('B',True)[3];common=(ids>=0)&(data('N',True)[3]>=0)
    ref=np.load(d/'role_b1spectrum_w.npz')['ap'];print('spectrum',ref.shape)
    rows=[]
    for k,source,idx in [('b','termshift',0),('b','termreader',1),('n','termreader',2),('n','termshift',3)]:
        o=np.load(d/('role_'+k+source+'.npz'))
        assert o['code']==sha(p.with_name('role_b'+source+'.py')) and o['dev']==str(int(k=='n'))
        assert o['ref']==sha(d/'native_support.npz') and o['ev']==r['ev'] and o['ck']==r['ck']
        if idx in (1,2):np.testing.assert_array_equal(o['ids'],ids)
        u,w,c,b,h,j=o['a'][:,:,0].astype(float).T
        if idx==1:np.testing.assert_array_equal(w,ref.reshape(4,2,-1)[0,1])
        else:np.testing.assert_array_equal(w,r[('B','X','W','N')[idx]][:,0])
        rows.append(np.stack([w-u,(c-u+w-b)/2,(b-u+w-c)/2]))
        print(idx,'mean AP',np.round([100*u.mean(),100*w.mean()],6))
    for label,m in [('all',np.ones(len(y),bool)),('18',ids[y]>=0),('17',common[y])]:
        print(label)
        for i,j in [(1,0),(2,1),(2,0),(3,2),(3,0)]:
            if label=='18' and i==3:continue
            for z,v in zip(['total','name','rest'],rows[i]-rows[j]):
                if label=='all' and z!='total':continue
                summary(y[m],str((i,j))+z,v[m])


if __name__=='__main__':report()
