from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');g=r['g'];s=r['s'];y=g[s];n=np.bincount(y)
    u=np.load(d/'role_bmated.npz')['V20'][:,0]
    assert n.sum()==14179 and len(g)==17100
    def ci(key,x,wt):
        v=100*(W@x)/(W@wt);lo,hi=np.quantile(v[1:],[.025,.975]);print(key,'%+.5f [%.5f, %.5f] %d/25'%(v[0],lo,hi,(x>0).sum()))
    for i,k in enumerate('bn'):
        name='role_'+k+'patchcpu';f=d/(name+'.npz');v=np.load(f);x=v['values'].astype(float)
        assert v['code']==sha(p.with_name(name+'.py')) and v['base']==sha(d/'native_support.npz')
        assert v['dev']==str(i) and v['wb']==sha(p.with_name('role_writebind.py')) and v['ck']==r['ck']
        print(name,sha(f),v['check'],v['err'],v['mae']);assert v['check'].max()<5e-5
        assert np.isfinite(x).all() and x.min()>=0 and x.max()<1.00001 and x.shape==(14179,12)
        assert v['ev']==r['ev'] and v['err']<1e-5 and v['mae']<1.e-7
        old=np.load(d/('role_'+k+'patchtest.npz'))['values']
        print('CPU vs GPU ranking / batch max and mean',v['cmp'].max(0),v['cmp'].mean(0))
        print('diagnostic shift per column',np.round(100*(x-old).mean(0),6))
        A,U,P,PA,PM,PI,PK,O,OA,OM,OI,OK=x.T
        for label,w in [('A',A),('U',U),('P',P),('O',O),('P-A',P-A),('P-O',P-O),('keepP-A',PA-A),('keepO-A',OA-A),('meanP',PM),('meanO',OM),('sameP',PI),('sameO',OI),('peakP',PK),('peakO',OK)]:ci(label,np.bincount(y,weights=w),n)
        a=[];ys=[];count=0;change=np.column_stack([P-A,P-O,PK-A])
        for j in np.unique(s):
            ix=np.where(s==j)[0];h,t=np.where(u[ix,None]>u[ix][None,:])
            if not len(h):continue
            a.append(change[ix[np.array([h,t])]].mean(1));ys.append(g[j]);count+=len(h)
        assert (len(a),count)==(2499,35852)
        a=np.array(a);ys=np.array(ys)
        E,H=np.array([a[ys==j].mean(0) for j in range(25)]).transpose(1,0,2)
        for key,x in [('easy',E),('hard',H),('gap',E-H)]:
            for j,tag in enumerate(('P-A','P-O','peak-A')):ci(key+' '+tag,x[:,j],np.ones(25))
if __name__=='__main__':main()
