from .role_readspread_report import p,d,np,sha,W
import json

def main():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];ix=np.arange(len(y))
    names=json.loads((d.parent/'ext1-visual-error-audit/results/zero.json').read_bytes())['classes']
    j=json.loads((d/'role_b1coverage.json').read_bytes())['indices'];l=np.array([j[n.lower().replace('_',' ')] for n in names])
    u,v=[np.load(d/('role_'+k+'sharedcomp.npz'))['idx'] for k in 'bn'];mapping=dict(zip(u,v));outside=np.setdiff1d(np.arange(32875),v)
    n=np.array([mapping.get(x,-1) if x<601 else outside[x-601] for x in l]);assert len(y)==14179
    for k in 'BWN':
        bank='n' if k=='N' else 'b';size=32875 if k=='N' else 601
        f=d/('role_'+bank+'onepanel.npz');a=np.load(f);old=np.load(d/('role_'+bank+'omitpanel.npz'))
        assert a['code']==sha(p.with_name('role_bonepanel.py')) and a['ref']==sha(d/'native_support.npz') and a['ck']==r['ck'] and a['dev']==str(int(k=='N'))
        print(k,sha(f));top=r[k+'qt'] if k!='B' else np.load(d/'role_bnoun.npz')['idx']
        correct=(n if k=='N' else np.where(l<601,l,-1))[y];ok=(correct>=0)&(top!=correct);out=[]
        for seed in [43,44]:
            g=np.random.default_rng(seed).permutation(size)%16;h=g[top];t=g[correct];ok&=h!=t
            x=a[k+str(seed)];prior=old[k+str(seed)]
            assert np.array_equal(x[:,0],prior[:,0]) and np.array_equal(x[:,-16:],prior[:,1:])
            assert np.isfinite(x).all() and 0<=x.min()<=x.max()<1.00001
            q=x[:,1:17];both=x[:,-16:];D=q[ix,h]-q[ix,t];F=both[ix,h]-both[ix,t]
            out.append(np.stack([D,F,F-D,(q.sum(1)-16*q[ix,t])/15,(both.sum(1)-16*both[ix,t])/15]))
        z=np.mean(out,0);print('discordant',ok.sum())
        for tag,x in zip(['sketch','both','effect'],z):
            b=W@np.bincount(y[ok],minlength=25);u=W@np.bincount(y[ok],weights=x[ok],minlength=25);s=100*u[b>0]/b[b>0]
            print(tag,np.round([s[0],*np.quantile(s[1:],[.025,.975])],5))
        for i,name in enumerate(names):
            m=(y==i)&(correct>=0)
            if m.any():print(name,np.round(100*z[3:,m].mean(1),4))
if __name__=='__main__':main()
