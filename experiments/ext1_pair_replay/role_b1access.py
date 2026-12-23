"""Post-scoring name access curves. No oracle words are ever returned to retrieval."""
from pathlib import Path
from .role_b1inverse import io,t,nt,pv,np
from . import role_b1inverse as inv


def curves(order,atoms,y,src,D):
    # atoms has shape (class, name, evaluation depth).
    s = order.shape[1]
    f = atoms[y].gather(1,order[:,:,None].expand(-1,-1,2))
    best = f.cummax(1).values
    assert t.equal(best[:,-1],atoms.amax(1)[y])
    reach = (best<D[:,None,:]).sum(1)+1
    end = (best<best[:,[-1]]).sum(1)+1
    assert reach.max()<=s+1 and end.max()<=s
    source = 1./src.bincount()[src].double()
    agg = t.zeros((2,25,s,2),device=f.device,dtype=t.double)
    for k in range(25):
        rows = best[y==k].double()
        agg[0,k] = rows.sum(0)
        agg[1,k] = (rows*source[y==k,None,None]).sum(0)
    return agg.cpu().numpy(),t.stack([reach,end],2).short().cpu().numpy()


@t.inference_mode()
def run():
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    q,g = c['q'].cuda(),c['g'].cuda()
    W = c['W'].cuda()
    model = pv.rebuild(*c['W'])
    def rank(x):
        return x.argsort(dim=1,descending=True,stable=True)
    orders = [rank(inv.source(model,x)) for x in [q,g]]
    orders += [rank(100*(x@t0.T)) for x in [q,g] for t0 in W]
    # Oracle attaches metadata only after every image has its own ordering.
    names = ['role_b1atoms','role_b1shape','role_b1interfere_ctrl']
    files = [io.OUT/(stem+'.npz') for stem in names]
    a,b,v = [np.load(path) for path in files]
    assert b['tags'][0]=='base' and v['tags'][3]=='native'
    for f in (b,v):
        for k in ('g','src','ref','ck','cache'):
            np.testing.assert_array_equal(a[k],f[k])
    src = t.from_numpy(a['src']).long().cuda()
    y = t.from_numpy(a['g']).long().cuda()[src]
    results,access = [],[]
    for i,order in enumerate(orders):
        j = 0 if i<2 else 3
        D = b['values'][0] if j==0 else v['values'][3]
        D = t.from_numpy(D[:,[0,2]]).cuda()
        A = t.from_numpy(a['atoms'][j][:,:,[0,2]]).cuda()
        ix = order[src] if i in (1,4,5) else order
        agg,ranks = curves(ix,A,y,src,D)
        results.append(agg)
        access.append(ranks)
        print(i,agg[0].sum(0)[[0,1,3,7,-1],0]/len(src),flush=True)
    np.savez_compressed(io.OUT/(Path(__file__).stem+'.npz'),sums=results,ranks=access,
        tags=['B1 sketch','B1 photo','W sketch D','W sketch F','W photo D','W photo F'],
        names=names,inputs=[io.sha(path) for path in files],src=a['src'],g=a['g'],
        code=io.sha(__file__),nt=io.sha(nt.__file__),pv=io.sha(pv.__file__),
        inv=io.sha(inv.__file__),ck=io.visual.CHECKPOINT_SHA,cache=ref['cache'],
        ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
