"""Post-hoc comparisons within a query. Always preserve the original gallery."""
from .role_zwinner_report import read,np,avg


def main():
    f,y,hit=read()
    q,g=f['query'].astype(float),f['gallery'].astype(float)
    v=f['terms'].astype(float)
    w=f['word']
    def sides(x):
        return np.where(hit,x[:,0],x[:,2]),np.where(hit,x[:,2],x[:,0])
    def diff(x):
        a,b=sides(x)
        return a-b
    t,u=sides(w)
    within=(t<601)==(u<601)
    gap=diff(np.log(v[:,:,0]))
    ratio=diff(v[:,:,1])
    decisive=abs(gap)<.1
    comparable=abs(ratio)<.05
    print('top photos from the two roles, supplemental only')
    freq=(t>=601).astype(int)*2+(u>=601)
    print('OO OE EO EE',np.bincount(freq))
    error=abs(diff(q[:,:,0])-diff(np.log(q[:,:,1]))+
              diff(np.log(np.where(w<601,.5/601,.5/32520))))
    # Stored per-query logits were read in batches of 64. Only the final
    # incomplete GEMM has a different rounding path from the 512-row panel.
    last=(len(hit)//64)*64
    print('logit identity max error, complete and last panel',error[:last].max(),error[last:].max())
    assert error[:last].max()<1.e-6 and error[last:].max()<5.e-5
    for k,mask in [('different',t!=u),('different within group',(t!=u)&within),
                   ('different across groups',~within),('same near',(t==u)&decisive),
                   ('different near',(t!=u)&decisive),('different near, matched share',(t!=u)&decisive&comparable),
                   ('different near, same group',(t!=u)&within&decisive)]:
        print(k,mask.sum(),'classes',len(np.unique(y[mask])))
        for key,x in [('base',gap),('share',ratio),('Q L',diff(q[:,:,0])),
                      ('G L',diff(g[:,:,0])),('Q log p',diff(np.log(q[:,:,1]))),
                      ('G log p',diff(np.log(g[:,:,1]))),('R',diff(np.log(v[:,:,2]))),
                      ('G',diff(np.log(v[:,:,3])))]:
            print(key,avg(y,x,mask,1))


if __name__=='__main__':
    main()
