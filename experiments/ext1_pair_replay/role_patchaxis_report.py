from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');g=r['g'];y=g[r['s']];n=np.bincount(y)
    assert len(g)==17100 and n.sum()==14179
    def ci(key,x,ref=.5):
        a=np.bincount(y,weights=x);t=100*(W@a)/(W@n);lo,hi=np.quantile(t[1:],[.025,.975]);print(key,'%.5f [%.5f, %.5f] %d/25'%(t[0],lo,hi,(a>ref*n).sum()))
    for i,k in enumerate('bn'):
        name='role_'+k+'patchaxis';f=d/(name+'.npz');v=np.load(f);x=v['values'].astype(float)
        assert v['code']==sha(p.with_name(name+'.py')) and v['base']==sha(d/'native_support.npz') and v['ev']==r['ev']
        assert v['dev']==str(i) and v['ck']==r['ck'] and v['check'].max()<5e-5 and v['err']<1e-5 and v['mae']<1e-7
        assert np.isfinite(x).all() and x.min()>=0 and x.max()<=1 and x.shape==(14179,7)
        print(name,sha(f),v['check'],v['err'],v['mae'])
        cover,cl,ch,ca,rl,rh,ra=x.T
        ci('baseline',r['BN'[i]][:,0]);ci('covered',cover)
        for label,l,h,a in [('centered',cl,ch,ca),('residual',rl,rh,ra)]:
            for tag,z in [('before',l),('after',h),('both',(l+h)/2),('auc',a)]:ci(label+' '+tag,z)
        ci('loss-near',(cl+ch-rl-rh)/2,0);ci('loss-auc',ca-ra,0)
if __name__=='__main__':main()
