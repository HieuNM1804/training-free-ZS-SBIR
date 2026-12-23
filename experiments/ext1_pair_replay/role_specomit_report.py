from .role_gaprun_report import np,p,d,sha,summary
from .role_tailgroup_report import data

def report():
    r=np.load(d/'native_support.npz');y,_,_,ids,_,_=data('B',True)
    u=np.load(d/'role_bomitpanel.npz');v=np.load(d/'role_nomitpanel.npz')
    for i,a in enumerate((u,v)):
        assert a['code']==sha(p.with_name('role_bomitpanel.py')) and str(a['dev'])==str(i) and a['ck']==r['ck'] and a['ref']==sha(d/'native_support.npz')
    rows={}
    for k in 'BWN':
        key='N' if k=='N' else 'B';_,_,_,ix,size,_=data(key,True);h=ix[y]>=0
        a=v if k=='N' else u;seedrows=[]
        for seed in [43,44]:
            A=a[k+str(seed)];g=np.random.default_rng(seed).permutation(size)%16
            assert np.abs(A[:,0]-r[k][:,0]).mean()<2e-5 and A.shape==(14179,17)
            own=A[np.arange(len(y)),1+g[ix[y]]];ctrl=(A[:,1:].sum(1)-own)/15
            seedrows.append(np.stack([A[:,0],ctrl,own]))
        rows[k]=np.stack(seedrows);b,c,z=rows[k].mean(0)
        print(k,'full ctrl omit',100*rows[k][:,:,h].mean((0,2)))
        summary(y[h],k+' cost',(c-z)[h])
    h=ids[y]>=0
    for seed,raw in zip([43,44,0],list(rows['W']-rows['B'])+[(rows['W']-rows['B']).mean(0)]):
        b,c,z=raw[:,h];print('seed',seed)
        for name,x in [('base',b),('other',c),('own',z),('diff',c-z)]:summary(y[h],name,x)
    _,_,_,ix,_,_=data('N',True);m=h&(ix[y]>=0)
    for k in 'BWN':
        b,c,z=rows[k].mean(0)[:,m];summary(y[m],k+' same classes',c-z)
if __name__=='__main__':report()
