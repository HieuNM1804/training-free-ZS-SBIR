from .role_readspread_report import p,d,np,sha,W
import json

def main():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']]
    names=json.loads((d.parent/'ext1-visual-error-audit/results/zero.json').read_bytes())['classes']
    j=json.loads((d/'role_b1coverage.json').read_bytes())['indices'];l=np.array([j[n.lower().replace('_',' ')] for n in names])
    u,v=[np.load(d/('role_'+k+'sharedcomp.npz'))['idx'] for k in 'bn'];C=dict(zip(u,v));outside=np.setdiff1d(np.arange(32875),v)
    n=np.array([C.get(x,-1) if x<601 else outside[x-601] for x in l]);assert len(y)==14179
    def stat(name,x,m):
        a=W@np.bincount(y[m],weights=x[m],minlength=25);b=W@np.bincount(y[m],minlength=25);z=100*a[b>0]/b[b>0]
        print(name,m.sum(),np.round([z[0],*np.quantile(z[1:],[.025,.975])],4))
    for k in 'BWN':
        bank='n' if k=='N' else 'b';size=32875 if k=='N' else 601
        a=np.load(d/('role_'+bank+'omitpanel.npz'));assert a['code']==sha(p.with_name('role_bomitpanel.py')) and a['ref']==sha(d/'native_support.npz')
        top=r[k+'qt'] if k!='B' else np.load(d/'role_bnoun.npz')['idx']
        correct=(n if k=='N' else np.where(l<601,l,-1))[y];rx=np.arange(len(y));ok=(correct>=0)&(top!=correct)
        print(k,'n different',ok.sum());results=[]
        for seed in [43,44]:
            f=np.random.default_rng(seed).permutation(size)%16;h=f[top];t=f[correct]
            x=a[k+str(seed)][:,1:];qh=x[rx,h];tt=x[rx,t];ctrl=(x.sum(1)-qh-tt)/14
            ok&=h!=t
            results.append(np.stack([ctrl-qh,ctrl-tt,qh-tt,1.*(tt<qh),1.*(x.argmin(1)==h),1.*(x.argmin(1)==t)]))
        z=np.mean(results,0)
        for name,x in zip(['top loss','label loss','label excess','label worse fraction','top worst','label worst'],z):stat(name,x,ok)
        base=(correct>=0)&(top!=correct)
        for seed in [43,44]:
            f=np.random.default_rng(seed).permutation(size)%16;h=f[top];t=f[correct];x=a[k+str(seed)][:,1:]
            delta=x[rx,h]-x[rx,t]
            stat('all discordant '+str(seed),delta,base)
            stat('seed specific '+str(seed),delta,base&(h!=t))
        source=r['s'][ok];count=np.bincount(source);ix=np.flatnonzero(count);label=r['g'][ix]
        means=np.bincount(source,weights=z[2,ok])[ix]/count[ix]
        u=W@np.bincount(label,weights=means,minlength=25);b=W@np.bincount(label,minlength=25);v=100*u[b>0]/b[b>0]
        print('equal source',len(ix),np.round([v[0],*np.quantile(v[1:],[.025,.975])],4))
        for i,name in enumerate(names):
            m=ok&(y==i)
            if m.any():print(name,m.sum(),np.round(100*z[:,m].mean(1),3))
if __name__=='__main__':main()
