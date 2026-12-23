"""Exact four-factor path decomposition. All states are prespecified controls."""
from itertools import permutations
from .role_readspread_report import d,p,sha,np,W
from .role_contrast_report import effect


def read(name,j):
    path = d/(name+'.npz')
    f = np.load(path)
    b = np.load(d/'role_b1channel.npz')
    for key in ('src','g','ck','ref','nt','inv','pv','cache','evaluator','gpu'):
        np.testing.assert_array_equal(f[key],b[key])
    assert f['code']==sha(p.with_name(name+'.py'))
    assert f['body']==sha(p.with_name('role_b1spectrum.py'))
    assert f['which']==j and f['err'].max()<1.e-6
    print(name,sha(path),f['gpu'],'clamps',f['clamp'].sum(0),'err',f['err'].max())
    assert f['clamp'].sum()==0
    a = np.concatenate([f['sums'],f['empty'][:,:,None]],2)
    ap = f['ap']
    assert a.shape==(8,25,5) and ap.shape==(8,14179)
    y = f['g'][f['src']]
    np.testing.assert_allclose(a[:,:,0],np.stack([np.bincount(y,v.astype(float)) for v in ap]),rtol=0,atol=1.e-6)
    return a.reshape(4,2,25,5),ap.reshape(4,2,14179),np.bincount(y)


def decompose(table):
    size = table.shape[4:]
    value = np.zeros((4,*size))
    for order in permutations(range(4)):
        ix = [0]*4
        for i in order:
            start = table[tuple(ix)]
            ix[i] = 1
            value[i] += (table[tuple(ix)]-start)/24
    np.testing.assert_allclose(value.sum(0),table[1,1,1,1]-table[0,0,0,0],rtol=0,atol=1.e-9)
    c = table.reshape(4,4,*size)
    parts = np.zeros((2,2,*size))
    for i in range(2):
        for j in range(2):
            for k in [0,1<<i]:
                for l in [0,1<<j]:
                    m,o = k+(2>>i),l+(2>>j)
                    parts[i,j] += (c[m,o]-c[m,l]-c[k,o]+c[k,l])/4
    np.testing.assert_allclose(parts.sum((0,1)),c[3,3]+c[0,0]-c[3,0]-c[0,3],atol=1.e-9,rtol=0)
    return value,parts


def test():
    i,j,k,l = np.indices((2,)*4)
    table = i+2*j+4*k+8*l+6*i*l+10*j*k+12*i*j*k*l
    a,b = decompose(table)
    np.testing.assert_allclose(a,[1+3+3,2+5+3,4+5+3,8+3+3])
    np.testing.assert_allclose(b,[[3,9],[13,3]])


def main():
    test()
    a,q,n = read('role_b1spectrum',0)
    b,g,r = read('role_b1spectrum_w',1)
    np.testing.assert_array_equal(n,r)
    full = np.concatenate([a,b],1)
    ap = np.concatenate([q,g],1)
    for j,suffix in enumerate(['','_w']):
        f = np.load(d/('role_b1channel'+suffix+'.npz'))
        np.testing.assert_array_equal(ap[3*j,[0,3]],f['ap'])
        np.testing.assert_allclose(full[3*j,[0,3],:,:4],f['sums'],atol=1.e-8,rtol=0)
        np.testing.assert_array_equal(full[3*j,[0,3],:,4],f['empty'])
    print('order then levels, B1=0, W0=1; mAP P100 mAP200 P200 empty')
    for i in range(4):
        for j in range(4):
            total = full[i,j].sum(0)
            print(format(i,'02b'),format(j,'02b'),np.round(100*total[:4]/n.sum(),5),int(total[-1]))
    values,pairs = decompose(full.reshape(2,2,2,2,25,5))
    print('contrasts mAP P100 mAP200 P200 empty rate')
    for k,x in zip(['sketch order','sketch levels','photo order','photo levels'],values):
        effect(k,x,n)
    effect('levels minus orders',values[1]+values[3]-values[0]-values[2],n)
    for i,u in enumerate(['order','levels']):
        for j,v in enumerate(['order','levels']):
            effect('joint '+u+' '+v,pairs[i,j],n)
    effect('level interaction minus rest',2*pairs[1,1]-pairs.sum((0,1)),n)
    for k in (0,1):
        for tag,ix in [('level',2*k),('order',k)]:
            end = ix+(1 if tag=='level' else 2)
            effect(tag+' interaction fixed '+str(k),full[ix,ix]+full[end,end]-full[ix,end]-full[end,ix],n)


if __name__=='__main__':
    main()
