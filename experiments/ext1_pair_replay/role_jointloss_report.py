from .role_tailword_report import np,d,summary
from itertools import permutations

def check(y,s,a,b,label):
    print(label)
    for nm,val in [('winAP',a>0),('lose99',b<0),('both',(a>0)&(b<0)),('winboth',(a>0)&(b>0)),('APwin_lose99',a*(a>0)*(b<0)),('APwin',a*(a>0))]:
        summary(y,nm,val.astype(float))
    for group,z in [('class',y),('source',s)]:
        _,i,n=np.unique(z,return_inverse=True,return_counts=True);i=i.ravel()
        def center(x):return x-np.bincount(i,weights=x)[i]/n[i]
        summary(y,group+' excess pp',center((a>0)*1.)*center((b<0)*1.))
        x,h=center(a),center(b)
        summary(y,group+' corr scaled',x*h/(x.std()*h.std()))

def report():
    r=np.load(d/'native_support.npz');s=r['s'];y=r['g'][s]
    z=np.concatenate([np.load(d/('role_'+k+'poolfactor.npz'))['a'].reshape(4,2,len(y),6) for k in 'bn'],1).reshape(16,len(y),6)
    N=np.load(d/'role_npoolstage.npz')['a'][1]
    for name,row in zip('BWN',[z[0],z[-1],N]):np.testing.assert_array_equal(row[:,:2],r[name][:,:2])
    v=np.zeros_like(z[0])
    for order in permutations(range(4)):
        mask=0
        for bit in order:
            if bit==0: v+=z[mask+1]-z[mask]
            mask|=1<<bit
    for label,x in [('W-B',z[-1]-z[0]),('N-B',N-z[0]),('photo-levels',v/24)]:
        b=x[:,3];b[abs(b)<1e-12]=0
        check(y,s,x[:,0],b,label)
if __name__=='__main__':report()
