"""Separate unavoidable swaps, choosing among names, and abstention, Ext-1."""
from .role_swapmatched_report import cases,np,W

def report():
    for k in 'BN':
        for mode,y,sel,gain,_,conf,own,prob in cases(k):
            if mode=='close': continue
            n=len(y)
            for label,mask in [('any',conf>=0),('higher',conf>own)]:
                q=sel[mask];g=gain[mask,0];count=np.bincount(q,minlength=n)
                forced=np.full(n,-np.inf);np.maximum.at(forced,q,g);forced[count==0]=0
                best=forced.clip(min=0);rnd=np.zeros(n);np.add.at(rnd,q,g/count[q])
                keep=np.zeros(n);np.add.at(keep,q,g.clip(min=0)/count[q])
                def choose(x):
                    idx=np.argsort(-x[mask],kind='stable');u,i=np.unique(q[idx],return_index=True)
                    out=np.zeros(n);out[u]=g[idx[i]];return out
                rank=choose(prob);donor=choose(conf)
                assert np.all(best>=keep-1e-7) and np.all(forced>=rnd-1e-7)
                for name,test in [('full',count>=0),('multi',count>=2)]:
                    den=W@np.bincount(y[test],minlength=25);assert den.min()>0
                    print(k,mode,label,name,test.sum())
                    for title,v in [('random',rnd),('donor',donor),('rank',rank),('rank-random',rank-rnd),('donor-random',donor-rnd),('forced',forced),('best',best),('choice',forced-rnd),('abstain',best-forced),('random-keep',keep)]:
                        z=100*(W@np.bincount(y[test],weights=v[test],minlength=25))/den
                        print(title,np.round([z[0],*np.quantile(z[1:],[.025,.975])],5))

if __name__=='__main__':report()
