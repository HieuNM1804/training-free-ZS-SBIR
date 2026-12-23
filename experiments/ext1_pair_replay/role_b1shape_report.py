"""Trace top-200 failures, separating photo offset, length and ordered shape."""
from .role_readspread_report import d,p,sha,np
from .role_contrast_report import effect


def read(part,ref):
    stem = 'role_b1shape'+('_w' if part else '')
    path = d/(stem+'.npz')
    f = np.load(path)
    for key in ('src','g','ck','inv','pv','nt','ec','evaluator','gpu','ref','cache'):
        np.testing.assert_array_equal(f[key],ref[key])
    for key,name in [('code',stem),('body','role_b1shape'),('sp','role_b1spectrum')]:
        assert f[key]==sha(p.with_name(name+'.py'))
    assert f['part']==part and f['check'].max()<1.e-6
    assert f['errors'].max()<1.e-6 and np.abs(f['bounds']).max()<=1
    print(stem,sha(path),f['gpu'],'err',f['errors'].max(),'check',f['check'])
    a = f['values'].astype(float)
    assert a.shape==(4,14179,4) and (a>=0).all() and (a<=1+1.e-6).all()
    return list(f['tags']),a


def main():
    ref = np.load(d/'role_b1channel.npz')
    tags,a = read(0,ref)
    more,b = read(1,ref)
    tags += more
    assert tags==['base','center','00','01','10','11','recenter','end']
    full = np.concatenate([a,b])
    y = ref['g'][ref['src']]
    n = np.bincount(y)
    empty = full[:,:,2]==0
    assert np.array_equal(empty,full[:,:,3]==0)
    totals = np.stack([np.column_stack([np.bincount(y,t) for t in row.T])
                       for row in np.concatenate([full,empty[:,:,None]],axis=2)])
    np.testing.assert_array_equal(full[[0,7],:,0],ref['ap'])
    np.testing.assert_array_equal(totals[[0,7],:,4],ref['empty'])
    np.testing.assert_allclose(totals[[0,7],:,:4],ref['sums'],rtol=0,atol=1.e-7)
    print('tag mAP P100 mAP200 P200 empty')
    for k,tag in enumerate(tags):
        print(tag,(100*full[k].mean(0)).round(6),int(empty[k].sum()))
    print('transitions, new empty and recovered')
    for i,j in [(0,1),(1,2),(2,3),(2,4),(3,5),(4,5),(5,6),(6,7),(5,7),(0,7)]:
        print(tags[i],tags[j],int((~empty[i]&empty[j]).sum()),int((empty[i]&~empty[j]).sum()))
    b,c,u,v,w,z,r,t = totals
    order = (w-u+z-v)/2
    shape = (v-u+z-w)/2
    parts = [c-b,u-c,order,shape,t-z]
    np.testing.assert_allclose(sum(parts),t-b,rtol=0,atol=1.e-8)
    print('delta mAP P100 mAP200 P200 pct empty')
    for name,part in zip(['center','unit B','order','shape','restore W'],parts):
        effect(name,part,n)
    effect('check shift',t-r,n)
    effect('both lengths',u-c+t-z,n)
    effect('order x shape',u+z-v-w,n)
    effect('total',t-b,n)
    print('base group count median old and new hits@200, AP and AP@200 changes across all queries')
    for i in (0,5):
        for old,new in ((0,1),(1,0),(0,0),(1,1)):
            h = (empty[i]==old)&(empty[7]==new)
            change = (full[7,h]-full[i,h]).sum(0)*100/len(h)
            hits = np.rint(full[[i,7]][:,h,3]*200)
            print(tags[i],old,new,int(h.sum()),np.median(hits,axis=1),change[[0,2]].round(6))


if __name__=='__main__':
    main()
