"""Compare controlled direct and attention effects on true AP and on first-name AP."""
from .role_readspread_report import d,p,sha,np,W
from .role_contrast_report import effect


def read(j):
    stem = 'role_b1penult'+('_w' if j else '')
    path = d/(stem+'.npz')
    f = np.load(path)
    old = np.load(d/('role_b1interfere_ctrl.npz' if j else 'role_b1shape.npz'))
    for k in ('ck','cache','ref','pv','nt','inv','g','src','gpu','evaluator','ec'):
        anchor = old if k in old else np.load(d/'role_b1shape.npz')
        np.testing.assert_array_equal(f[k],anchor[k])
    for k,name in [('code',stem),('body','role_b1penult'),('wb','role_writebind')]:
        assert f[k]==sha(p.with_name(name+'.py'))
    assert f['role']==j and f['errors'].max()<1.e-6
    y = f['g'][f['src']]
    n = np.bincount(y)
    v = f['values'].astype(float)
    assert v.shape==(4,14179,4) and (v>=0).all() and (v<=1.000001).all()
    np.testing.assert_array_equal(v[-1],old['values'][3*j])
    empty = v[:,:,2]==0
    np.testing.assert_array_equal(empty,v[:,:,3]==0)
    idx = f['top']
    assert idx.shape==(6,14179) and idx.min()>=0 and idx.max()<601
    a = np.load(d/'role_b1atoms.npz')['atoms'][3*j,:,:,0]
    H = a[y[None,:],idx].astype(float)
    trace = np.load(d/'role_b1trace.npz')['sums']
    for l,k in [(3,24),(4,21),(5,22)]:
        np.testing.assert_allclose(np.bincount(y,H[l]),trace[k,j,:,0],atol=1.e-8,rtol=0)
    print(stem,sha(path),f['gpu'],f['errors'].max(),'six features',f['digest'])
    print('ij H mAP P100 mAP200 P200 empty')
    full = np.concatenate([v,H[:4,:,None],empty[:,:,None]],2)
    for i,x in enumerate(full):
        print(format(i,'02b'),(100*x.mean(0)[[4,0,1,2,3]]).round(6),int(empty[i].sum()))
    def agg(z):
        return np.column_stack([np.bincount(y,r) for r in z.T])
    def entry(label,z):
        effect(label,agg(z),n)
    print('change mAP P100 mAP200 P200 H percentage empty')
    a,b,c,o = full
    direct = (o-b+c-a)/2
    attention = (o-c+b-a)/2
    np.testing.assert_allclose(direct+attention,o-a,rtol=0,atol=1.e-10)
    for name,diff in [('direct',direct),('attention',attention),('interaction',o+a-b-c),
                      ('direct removal',b-o),('attention removal',c-o),('both removed',a-o)]:
        entry(name,diff)
    print('selection ceilings vs native: all and @200 selected separately')
    for name,z in [('keep attention',full[[1,3]]),('all four',full)]:
        upper = z[:,:,:4].max(0)-o[:,:4]
        entry(name,upper)
    print('local H groups size, mean change in H at MLP11, average direct and attention AP effects, summed AP effects across all queries')
    change = H[5]-H[4]
    for name,sel in [('down',change<0),('same',change==0),('up',change>0)]:
        assert sel.any()
        mat = np.column_stack([change,direct[:,0],attention[:,0]])
        print(name,sel.sum(),(100*mat[sel].mean(0)).round(5),
              (100*mat[sel,1:].sum(0)/len(y)).round(5))
        entry(name+' on total',mat*sel[:,None])
    return str(f['digest'])


def main():
    first = read(0)
    assert read(1)==first


if __name__=='__main__':
    main()
