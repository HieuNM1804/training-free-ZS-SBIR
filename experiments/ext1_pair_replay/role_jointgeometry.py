"""No new scoring rule. Paired class/source covariance and query AP changes."""
from .radial import io, torch as t, np, metric, freeze, extract
from . import role_jointhead as jh, radial as rd


def read(mode, domain, data, ij, scale):
    role = 'photo' if domain=='g' else 'sketch'
    if mode=='R':
        for i,_,z,_ in extract(role,ij,scale,'R'):
            yield i,z
    else:
        yield from jh.stream(domain,data,ij,scale,mode=='shared',{'q':[],'g':[]},[])


@t.inference_mode()
def run():
    io.setup()
    t.set_num_threads(3)
    q,g = [freeze.cached(k) for k in ('sketch','photo')]
    ij = t.triu_indices(512,512,device='cuda')
    scale = (1+(ij[0]!=ij[1]).double()).sqrt()
    gallery = t.empty((17100,len(scale)),device='cuda')
    _,lab,s = io.labels()
    s,lab = s.long(),lab.long()
    y = lab[s]
    ids,j,n = s.unique(return_inverse=True,return_counts=True)
    assert lab[ids].bincount().eq(100).all() and len(s)==14179
    weight = n[j].double().reciprocal()
    grams,stats,aps,errors = [],[],[],[]
    for mode in ['R','shared','independent']:
        for l,z in read(mode,'g',g,ij,scale):
            gallery[l:l+len(z)] = z
        assert l+len(z)==17100
        photo = t.stack([gallery[lab==k].double().mean(0) for k in range(25)])
        print(mode,'gallery',flush=True)
        qsum = t.zeros(len(ids),len(scale))
        ap = []
        dot = t.zeros(25,dtype=t.double)
        normerr = (gallery.norm(dim=1)-1).abs().max().item()
        for l,z in read(mode,'q',q,ij,scale):
            sl = slice(l,l+len(z))
            normerr = max(normerr,(z.norm(dim=1)-1).abs().max().item())
            scores = (z@gallery.T).cpu()
            ap.append(metric.evaluate.batched_metrics(scores,y[sl],lab,0,100)[:,0])
            qsum.index_add_(0,j[sl],z.cpu())
            val = (z.double()*gallery[s[sl]].double()).sum(1).cpu()
            dot.index_add_(0,y[sl],val*weight[sl]/100)
        assert l+len(z)==14179
        sketch,src = [],[]
        for k in range(25):
            ix = t.where(lab[ids]==k)[0]
            a = qsum[ix].double().cuda()/n[ix,None].cuda()
            b = gallery[ids[ix]].double()
            m,r = a.mean(0),b.mean(0)
            sketch.append(m)
            U = (a-m).square().sum(1).mean()
            V = 1-a.square().sum(1).mean()
            W = (b-r).square().sum(1).mean()
            D = ((a-m)*(b-r)).sum(1).mean()
            src.append(t.stack([U,V,W,D,abs(D-(dot[k].cuda()-m@r))]))
        v = t.cat([t.stack(sketch),photo])
        grams.append((v@v.T).cpu().numpy())
        stats.append(t.stack(src).cpu().numpy())
        aps.append(t.cat(ap).double().numpy())
        errors.append(normerr)
        print(mode,aps[-1].mean(),normerr,stats[-1][:,-1].max(),flush=True)
    assert max(errors)<1e-4 and np.max(np.array(stats)[:,:,-1])<1e-6
    a = np.stack(aps)
    tot = []
    for k in range(25):
        u = a[:,y.numpy()==k]
        diff = np.stack([u[1]-u[2],u[1]-u[0]])
        tot.append(np.r_[u.sum(1),diff.clip(min=0).sum(1),diff.clip(max=0).sum(1),
                         (diff>0).sum(1), (diff<0).sum(1)])
    np.savez_compressed(io.OUT/'role_jointgeometry.npz',grams=grams,stats=stats,ap=np.array(tot),n=y.bincount().numpy(),
                        errors=errors,sk=q[-1]['sha256'],ph=g[-1]['sha256'],joint=io.sha(jh.__file__),rad=io.sha(rd.__file__),
                        ck=io.visual.CHECKPOINT_SHA,ev=io.sha(metric.evaluate.__file__),
                        gpu=t.cuda.get_device_name(),code=io.sha(__file__))


if __name__=='__main__':
    run()
