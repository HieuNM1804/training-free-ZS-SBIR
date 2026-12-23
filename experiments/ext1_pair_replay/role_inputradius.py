"""Verify the direction/length identity and localize an input spread reversal."""
from torch.nn import functional as F
from . import role_writebind as wb, role_bindingdepth as bd
from .radial import torch as t, io, np


def decomp(token, eps):
    x = token-token.mean(-1,keepdim=True)
    r = x.norm(dim=-1,keepdim=True)
    u = x/t.where(r>0,r,1.)
    v = bd.spread(x)
    rad = bd.spread(r)
    norm = x/(x.square().mean(-1,keepdim=True)+eps).sqrt()
    unit = bd.spread(u)
    rmean = r.mean(1).squeeze(-1)
    ang = rmean.square() - x.mean(1).square().sum(-1)
    base = rmean.square()*unit
    # Unit directions for nonzero vectors. Zero vectors carry no pair mass.
    sq = u.square().sum(-1)
    dist = sq[:,:,None]+sq[:,None,:]-2*(u@u.mT)
    exact = .5*((r@r.mT)*dist).mean((1,2))
    err = t.stack([(rad+ang-v).abs().max(), (exact-ang).abs().max()])
    return t.stack([bd.spread(token), v, bd.spread(norm), rad, ang, base, ang-base,
                    rad/v, ang/v, unit, rmean, r.squeeze(-1).min(1).values],-1),err


@t.inference_mode()
def run():
    reader = wb.setup()
    v = reader.visual
    mean, sd = [t.tensor(u, device='cuda')[:,None,None] for u in (io.CLIP_MEAN,io.CLIP_STD)]
    rows = []
    errors = []
    for paths in io.paths():
        values = []
        for rgb in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
            im = (rgb.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/sd
            conv = v.conv1(im).flatten(2).transpose(1,2)
            z = t.cat((v.class_embedding.expand(len(im),1,-1),conv),1)+v.positional_embedding
            info,err = decomp(conv.double()+v.positional_embedding[1:].double(),v.ln_pre.eps)
            u = v.ln_pre(z).transpose(0,1)
            l = reader.blocks[0].ln_1
            pre = F.layer_norm(u,(768,),None,None,l.eps)
            spans = t.stack([bd.spread(x[1:].transpose(0,1).double()) for x in (u,pre,l(u))],1)
            raw = t.cat((info[:,:3],spans),1)
            data = t.cat((info,spans,raw.log(),(info[:,2]/(768*info[:,9])).log()[:,None]),1)
            errors.append(err)
            values.append(data.cpu())
        a = t.cat(values)
        print(len(a),a.mean(0).numpy(),flush=True)
        assert len(a)==len(paths) and a.isfinite().all() and a[:,11].min()>0
        rows.append(a)
    e = t.stack(errors).amax(0).cpu().numpy()
    assert e.max()<1.e-8
    _,lab,src=io.labels()
    a,means = bd.summarize(*rows,lab,src)
    np.savez_compressed(io.OUT/'role_inputradius.npz',a=a,means=means,e=e,
                        ck=io.visual.CHECKPOINT_SHA,gpu=t.cuda.get_device_name(),
                        code=io.sha(__file__),wb=io.sha(wb.__file__),bd=io.sha(bd.__file__))


if __name__ == '__main__':
    run()
