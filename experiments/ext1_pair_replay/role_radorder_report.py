from .role_gaprun_report import np,p,d,sha,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']]
    for i,k in enumerate('bn'):
        name=['radexact','radorder'][i];tag='role_'+k+name;a=np.load(d/(tag+'.npz'));b=np.load(d/('role_'+k+'dirgain.npz'))
        assert a['code']==sha(p.with_name('role_b'+name+'.py')) and a['caller']==sha(p.with_name(tag+'.py'))
        assert a['ck']==r['ck'] and a['ref']==b['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['dev']==str(i)
        for t in ('BW' if i==0 else 'N'):
            np.testing.assert_array_equal(a[t+'s'],b[t+'s'])
            x=a[t+'0q'].astype(float);np.testing.assert_array_equal(x,r[t][:,:2]);prev={}
            for side in (['q'] if t=='B' else ['q','g','both']):
                m=np.stack([x]+[a[t+str(j)+side] for j in [1,2,3]])
                if side=='both' or t=='B':np.testing.assert_array_equal(m[3],b[t+'3'])
                assert m.shape==(4,14179,2) and np.isfinite(m).all()
                print(t,side,'mAP P100',100*m.mean(1))
                base,o,h,both=m[:,:,0];prev[side]=m[:,:,0]-base
                for label,val in [('order',o-base),('mass',h-base),('order-mass',o-h),('interaction',both-o-h+base)]:summary(y,label,val)
                if side=='both':
                    for j,a0 in enumerate(['order','mass','both'],1):summary(y,'QxG '+a0,(prev['both']-prev['q']-prev['g'])[j])
if __name__=='__main__':report()
