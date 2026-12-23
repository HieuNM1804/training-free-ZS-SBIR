"""Check the tiny effect of matmul batch size on W0 ordering, using frozen final CLS."""
from .role_b1trace import t,io,nt,np,Path,normalize,wb
from . import role_b1trace as trace


@t.inference_mode()
def run():
    reader = wb.setup()
    v = reader.visual
    ref,c = nt.cached()
    a = np.load(io.OUT/'role_b1atoms.npz')
    y = t.from_numpy(a['g'][a['src']]).long().cuda()
    A = t.from_numpy(a['atoms'][3,:,:,0]).cuda()
    data = io.META/'trace601_q.pt'
    old = np.load(io.OUT/'role_b1trace.npz')
    assert io.sha(data)==old['states']
    states = t.load(data,weights_only=True,mmap=True)
    x = t.cat([normalize(v.ln_post(s.cuda())@v.proj,dim=-1) for s in states[:,-1].split(64)])
    assert t.equal(x,c['q'].cuda())
    W = c['W'][0].cuda()
    small = t.cat([100*(v@W.T) for v in x.split(64)])
    full = 100*(x@W.T)
    arr,order = [],[]
    for logits in [small,full]:
        rank = logits.argsort(dim=1,descending=True,stable=True)
        order.append(rank)
        val = t.stack(trace.summarize(rank,A,y),1)
        arr.append(t.stack([val[y==k].sum(0) for k in range(25)]).cpu().numpy())
    delta = (small-full).abs()
    diff = order[0]!=order[1]
    print(delta.max(),diff.sum(),diff.any(1).sum(),diff[:,0].sum())
    np.savez_compressed(io.OUT/'role_b1trace_audit.npz',sums=arr,delta=float(delta.max()),
        disagreements=[int(diff.sum()),int(diff.any(1).sum()),int(diff[:,0].sum())],
        code=io.sha(__file__),body=io.sha(trace.__file__),old=io.sha(io.OUT/'role_b1trace.npz'),
        cache=ref['cache'],states=old['states'],gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
