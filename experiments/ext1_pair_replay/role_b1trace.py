"""Read the original CLS before and after each attention and MLP update."""
from pathlib import Path
from .role_b1inverse import t,np,io,nt,pv,normalize
from . import role_b1inverse as inv,role_bindingdepth as bd,role_writebind as wb


def extract(reader,paths,cache):
    v = reader.visual
    mu,sd = [t.tensor(a,device='cuda')[:,None,None] for a in (io.CLIP_MEAN,io.CLIP_STD)]
    states = []
    offset = 0
    for rgb in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
        img = (rgb.cuda().permute(0,3,1,2).contiguous().float()/255-mu)/sd
        z,_ = bd.pixels(v,img)
        layers = [z[0]]
        for block in reader.blocks:
            take = []
            hook = block.ln_2.register_forward_pre_hook(lambda _,inputs:take.append(inputs[0][0]))
            try:
                z = block(z)
            finally:
                hook.remove()
            assert len(take)==1
            layers.extend((take[0],z[0]))
        x = normalize(v.ln_post(z[0])@v.proj,dim=-1)
        assert t.equal(x,cache[offset:offset+len(x)].cuda())
        states.append(t.stack(layers,1).cpu())
        offset += len(x)
        if offset%4096==0 or offset==len(paths):
            print('verified',offset,flush=True)
    assert offset==len(cache)
    return t.cat(states)


def ranks(reader,states,W,model):
    v = reader.visual
    a,b = [],[]
    for s in states.split(64):
        x = normalize(v.ln_post(s.cuda())@v.proj,dim=-1)
        a.append(inv.source(model,x))
        b.append(100*(x@W.T))
    return [t.cat(z).argsort(dim=1,descending=True,stable=True) for z in (a,b)]


def summarize(order,table,y):
    n = len(y)
    w = t.arange(1,order.size(1)+1,dtype=t.double,device=y.device).log()
    val = table[y].gather(1,order).double()
    best = val.cummax(1).values
    r = ((best[:,[-1]]-best[:,:-1])*w.diff()).sum(1)/w[-1]
    return val[:,0],r


@t.inference_mode()
def run(path=__file__,role=0):
    reader = wb.setup()
    assert not any(p.requires_grad for p in reader.visual.parameters())
    ref,c = nt.cached()
    tag = ['q','g'][role]
    feats = extract(reader,io.paths()[role],c[tag])
    assert feats.shape==(len(c[tag]),25,768)
    cache_path = io.META/('trace601_'+tag+'.pt')
    if not cache_path.exists():
        t.save(feats,cache_path)
    else:
        assert t.equal(t.load(cache_path,weights_only=True,mmap=True),feats)
    model = pv.rebuild(*c['W'])
    W = c['W'][role].cuda()
    bank = io.OUT/'role_b1atoms.npz'
    f = np.load(bank)
    assert f['cache']==ref['cache'] and f['ck']==io.visual.CHECKPOINT_SHA
    src = t.from_numpy(f['src']).long().cuda()
    y = t.from_numpy(f['g']).long().cuda()[src]
    atom = t.from_numpy(f['atoms'][[0,3],:,:,0]).cuda()
    h,r,top = [],[],[]
    for k in range(25):
        rows = ranks(reader,feats[:,k],W,model)
        if role==1:
            rows = [row[src] for row in rows]
        hs,rs = zip(*(summarize(row,tab,y) for row,tab in zip(rows,atom)))
        h.append(t.stack(hs))
        r.append(t.stack(rs))
        top.append(t.stack([o[:,0] for o in rows]))
        print(k,t.stack(hs).mean(1).tolist(),t.stack(rs).mean(1).tolist(),flush=True)
    h,r,top = [t.stack(v).cpu() for v in (h,r,top)]
    change = h.diff(dim=0,prepend=h[:1])
    series = t.stack([h,r,change.clamp_min(0),(-change).clamp_min(0),
                      h.cummax(0).values,(top!=t.cat([top[:1],top[:-1]])).double()],-1)
    sums = t.stack([series[:,:,y.cpu()==k].sum(2) for k in range(25)],2)
    # Save only class totals for the report, with hashes of the intermediate states.
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),role=role,sums=sums.numpy(),
        g=f['g'],src=f['src'],bank=io.sha(bank),states=io.sha(cache_path),
        body=io.sha(__file__),code=io.sha(path),nt=io.sha(nt.__file__),bd=io.sha(bd.__file__),
        wb=io.sha(wb.__file__),inv=io.sha(inv.__file__),pv=io.sha(pv.__file__),
        cache=ref['cache'],ck=io.visual.CHECKPOINT_SHA,ref=io.sha(io.OUT/'native_support.npz'),
        gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
