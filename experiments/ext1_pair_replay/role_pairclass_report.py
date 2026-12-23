"""Compare other-source utility with other-class utility on identical pairs."""
from .role_pairidentity_report import cases,group,np,W
from .role_readspread_report import d,p,sha

def report():
    for k,tol,s,g,q,t,x,name,i,j,_ in cases():
        if tol!=1e-4:continue
        u,v=name[i],name[j];z=q[i];src=s[z];y=g[src];delta=t[i,1]-t[j,1]
        b=group(src,u,v);c=group(y,u,v);a=group(u,v)
        def reduce(z,w):return np.bincount(z,weights=w)/np.bincount(z)
        def parent(z,w):
            t=w[np.unique(z,return_index=True)[1]];assert (t[z]==w).all();return t
        bc=parent(b,c);ca=parent(c,a)
        sb=reduce(b,delta);sc=reduce(bc,sb);sa=reduce(ca,sc)
        n=np.bincount(bc)[c];m=np.bincount(ca)[a]
        same=sc[c]*n-sb[b];other=sa[a]*m-sc[c]
        def gain(S):return delta*.5*np.sign(np.where(abs(S)<1e-12,0.,S))
        for tag,ok in [('cross',(n>1)&(m>1)),('atom',n>1)]:
            if tag=='atom' and k=='N':continue
            Q,h=np.unique(z[ok],return_inverse=True);U,l=np.unique(s[Q],return_inverse=True);cls=g[U];D=W@np.bincount(cls,minlength=25)
            print(k,tag,'pairs eligible distinct queries sources classes',ok.sum(),sum(n>1),len(np.unique(a[ok])),len(Q),len(U),len(np.unique(cls)))
            def ci(nm,val):
                r=reduce(l.ravel(),reduce(h.ravel(),val[ok]));b=100*(W@np.bincount(cls,weights=r,minlength=25))[D>0]/D[D>0]
                print(nm,np.round(np.r_[b[0],np.quantile(b[1:],[.025,.975])],5))
            if tag=='atom':
                A=np.load(d/'role_b1atoms.npz');assert A['code']==sha(p.with_name('role_b1atoms.py'))
                X=A['atoms'][0].astype(float)[:,:,0];S=X[y,u]-X[y,v];T=(X.sum(0)[u]-X.sum(0)[v]-S)/24
            else:S,T=same,other
            for nm,val in [('target',gain(S)),('other',gain(T)),('diff',gain(S)-gain(T)),('oracle',abs(delta)*.5),('disagree',(S*T<0).astype(float))]:ci(nm,val)

if __name__=='__main__':report()
