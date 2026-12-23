"""Hold the two proposed names fixed and exclude the receiving source."""
from .role_recipient_report import cases,np,W


def group(*x):return np.unique(np.stack(x,1),axis=0,return_inverse=True)[1].ravel()


def report():
    for k,tol,s,g,q,t,x,name,i,j,nkeep in cases():
        src=s[q[i]];y=g[src];u=name[i];v=name[j];delta=t[i,1]-t[j,1]
        c=group(y,u,v);b=group(src,u,v);n=np.bincount(b);total=np.bincount(b,weights=delta)
        cid=c[np.unique(b,return_index=True)[1]];assert (cid[b]==c).all()
        outer=np.bincount(cid,weights=total/n)[c]-total[b]/n[b]
        h=np.sign(x[:,4::2]).sum(1);p=t[:,4]
        for key,ok,S in [('other',np.bincount(cid)[c]>1,outer),('same',n[b]>1,total[b]-delta)]:
            queries,idx,m=np.unique(q[i][ok],return_counts=True,return_inverse=True)
            sources,inv,l=np.unique(s[queries],return_counts=True,return_inverse=True)
            cls=g[sources];den=W@np.bincount(cls,minlength=25);valid=den>0
            print(k,tol,key,'pairs total queries sources classes',ok.sum(),len(i),len(queries),len(sources),len(np.unique(cls)))
            def stat(z):
                a=np.bincount(idx.ravel(),weights=z[ok])/m
                d=np.bincount(inv.ravel(),weights=a)/l
                return (W@np.bincount(cls,weights=d,minlength=25))[valid]/den[valid]
            # Exclude self or its entire source. Verify the vectorized signs directly.
            for row in np.flatnonzero(ok)[::113]:
                other=np.flatnonzero((c==c[row])&(src!=src[row])) if key=='other' else np.flatnonzero((b==b[row])&(np.arange(len(i))!=row))
                ref=(delta[other]/n[b[other]]).sum() if key=='other' else delta[other].sum()
                assert len(other)>0 and abs(ref-S[row])<1e-10
            def gain(v):return .5*delta*np.sign(np.where(abs(v)<1e-12,0.,v))
            actual=gain(S);attn=gain(h[i]-h[j]);prob=gain(p[i]-p[j]);opt=abs(delta)*.5
            for nm,e in [('transfer',actual),('oracle',opt),('attention',attn),('probability',prob),('vs attention',actual-attn),('vs probability',actual-prob)]:
                tmp=100*stat(e);print(nm,np.round(np.r_[tmp[0],np.quantile(tmp[1:],[.025,.975])],5))
            print('fraction',round(float(stat(actual)[0]/stat(opt)[0]),5))

if __name__=='__main__':report()
