"""Post-hoc top-name intervention on official B1 and Z scores."""
from .role_readspread_report import p,d,sha,np,W
import json

def main():
    r=np.load(d/'native_support.npz');s=r['s'];y=r['g'][s];z=r['N'][:,0].astype(float);w=r['W'][:,0].astype(float)
    names=json.loads((d.parent/'ext1-visual-error-audit/results/zero.json').read_bytes())['classes']
    path=d/'role_b1coverage.json';assert sha(path)=='8119293384855024b35671f2f82b0137e69f16e4cb39ebc67b2cce2bb8431fa9'
    j=json.loads(path.read_bytes())['indices'];l=np.array([j[n.lower().replace('_',' ')] for n in names])
    u,v=[np.load(d/('role_'+k+'sharedcomp.npz'))['idx'] for k in 'bn'];C=dict(zip(u,v));outside=np.setdiff1d(np.arange(32875),v)
    n=np.array([C.get(x,-1) if x<601 else outside[x-601] for x in l]);inside=np.isin(l,u)
    assert len(names)==25 and (n>=0).sum()==23 and inside.sum()==17
    def stat(tag,x,mask):
        a=np.bincount(y[mask],weights=x[mask],minlength=25);b=np.bincount(y[mask],minlength=25)
        ok=W@b>0;ci=100*(W[ok]@a)/(W[ok]@b);loo=(a.sum()-a)/(b.sum()-b)
        print(tag,len(x[mask]),'delta,median,wins,lo,hi,minLOO',np.round([ci[0],100*np.median(x[mask]),100*(x[mask]>0).mean(),*np.quantile(ci[1:],[.025,.975]),100*loo.min()],4))
    for tag,mask in [('inside',inside[y]),('outside',~inside[y]),('all',y>=0)]:stat(tag,z-w,mask)
    for bank,label,base in [('b',np.where(l<601,l,-1),r['B'][:,0]),('n',n,z)]:
        f=d/('role_'+bank+'axis.npz');a=np.load(f);b,h,e=a['data'][:,[0,4,8]].T
        assert a['code']==sha(p.with_name(f.stem+'.py')) and a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev']
        assert abs(b-base).mean()<1e-6
        t=np.load(d/('role_'+bank+'noun.npz'));i=t['idx'];assert t['ref']==sha(f) and abs(t['weight']-a['data'][:,-1]).max()<1e-6
        if bank=='n':np.testing.assert_array_equal(i,r['Nqt'])
        match=i==label[y];print(bank,'top exact',match.sum())
        for k,name in enumerate(names):
            m=y==k;print(name,m.sum(),np.round(100*np.array([match[m].mean(),b[m].mean(),h[m].mean(),e[m].mean(),w[m].mean(),(e[m]-w[m]).mean()]),4))
        for tag,mask in [('inside',inside[y]),('outside',~inside[y]),('all',y>=0)]:
            for key,v in [('head minus base',h-b),('rest minus base',e-b),('rest minus W',e-w)]:stat(tag+' '+key,v,mask)
        if bank=='n':
            for tag,mask in [('exact',match),('other',~match)]:
                m=mask&(~inside[y]);print(tag,'outside',m.sum(),'contribution to mean',round(100*(z-w)[m].sum()/(~inside[y]).sum(),5))
                stat(tag+' outside',z-w,m)
            for k in range(25):
                m=y==k;cnt=np.bincount(i[m],minlength=32875);v=np.argsort(-cnt,kind='stable')[:4]
                print('winner',names[k],label[k],int(cnt[label[k]]) if label[k]>=0 else '-',v,cnt[v])
if __name__=='__main__':main()
