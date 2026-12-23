"""Decompose image-specific interactions in the stock transformer. Never scores a gallery."""
from pathlib import Path
from torch.nn import functional as F
from . import role_writebind as wb
from .radial import torch as t, io, np


def center(z):
    return z-z.mean(-2, keepdim=True)


def spread(z):
    return center(z).square().sum(-1).mean(-1)


def decompose(x, q, k, check):
    # x [B,49,768], q [B,H,49,64], k [B,H,50,64] (CLS key first).
    logits = q @ k.mT / q.size(-1)**.5
    A = logits.softmax(-1)[..., 1:]
    mass = A.sum((-1, -2))
    P = wb.independent(A)
    I = (t.special.xlogy(A,A)-t.special.xlogy(A,P)).sum((-1,-2))/mass
    Q, K = center(q), center(k[...,1:,:])
    inter = Q @ K.mT / q.size(-1)**.5
    E = inter.square().mean((-1,-2))
    vx = spread(x)[:,None].expand_as(E)
    vq, vk = [z.square().sum(-1).mean(-1) for z in (Q,K)]
    geom = E*q.size(-1)/(vq*vk)
    stats = t.stack([I,I.log(),E.log(),2*vx.log(), (vq/vx).log(), (vk/vx).log(),
                     geom.log(), (I/E).log(), A.diagonal(dim1=-2,dim2=-1).sum(-1)/mass], -1)
    if check:
        L = A.log()
        L = center(center(L).mT).mT
        C, D = (Q.mT@Q)/Q.size(-2), (K.mT@K)/K.size(-2)
        g = (C*D).sum((-1,-2))/(vq*vk)
        t.testing.assert_close(L, inter, rtol=1.e-9, atol=1.e-10)
        t.testing.assert_close(g, geom, rtol=1.e-9, atol=1.e-10)
    return stats


def pixels(v, image):
    c = v.conv1(image).flatten(2).transpose(1,2)
    p = v.positional_embedding[1:].double()[None].expand_as(c)
    raw = c.double()
    parts = t.stack([spread(raw), spread(p), 2*(center(raw)*center(p)).sum(-1).mean(-1),
                     spread(raw+p)], -1)
    z = v.ln_pre(t.cat((v.class_embedding.expand(len(c),1,-1),c),1)
                 + v.positional_embedding).transpose(0,1)
    return z, parts


def extract(reader, paths, frozen):
    v = reader.visual
    mean, sd = [t.tensor(u, device='cuda')[:,None,None] for u in (io.CLIP_MEAN,io.CLIP_STD)]
    stats, raw = [], []
    pos = 0
    for rgb in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
        im = (rgb.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/sd
        z, diag = pixels(v, im)
        raw.append(diag.cpu())
        layers = []
        for block in reader.blocks:
            att = block.attn
            x = block.ln_1(z)
            qkv = F.linear(x,att.in_proj_weight,att.in_proj_bias)
            q, k = [a.transpose(0,1).reshape(len(im),50,12,64).transpose(1,2).double()
                    for a in qkv.chunk(3,dim=-1)[:2]]
            layers.append(decompose(x[1:].transpose(0,1).double(), q[:,:,1:], k, pos==0))
            z = block(z)
        y = F.normalize(v.ln_post(z[0]) @ v.proj,dim=-1)
        assert t.equal(y, frozen[pos:pos+len(y)].cuda())
        stats.append(t.stack(layers,1).cpu())
        pos += len(y)
        if pos%4096 == 0 or pos == len(paths):
            print('N',pos, 'MI', t.stack(layers,1)[...,0].mean((0,2)).tolist(), flush=True)
    assert pos == len(paths)
    return t.cat(stats), t.cat(raw)


def summarize(q, g, labels, s):
    y = labels[s]
    ids, inv, counts = s.unique(return_inverse=True, return_counts=True)
    assert labels[ids].bincount().eq(100).all()
    # Per-source sketch mean, preserving all original inputs.
    v = q.new_zeros((len(ids),*q.shape[1:])).index_add_(0, inv, q)
    v = v/counts.reshape((-1,) + (1,)*(q.ndim-1))
    def mean(data, c):
        return t.stack([data[c==i].mean(0) for i in range(25)])
    stats = t.stack([mean(v,labels[ids]),mean(g[ids],labels[ids]),mean(g,labels)])
    dt = (g[ids]-v).mean(0)
    t.testing.assert_close(stats[1].mean(0)-stats[0].mean(0),dt,rtol=1.e-9,atol=1.e-10)
    assert stats.isfinite().all() and len(y)==14179
    return stats.numpy(), t.stack([q.mean(0),g.mean(0)]).numpy()


@t.inference_mode()
def run():
    from . import native_ties as nt
    reader = wb.setup()
    assert not any(p.requires_grad for p in reader.visual.parameters())
    ref, cache = nt.cached()
    assert ref['ck']==io.visual.CHECKPOINT_SHA
    (q,qr),(g,gr) = [extract(reader, paths, cache[k])
                      for k,paths in zip(('q','g'),io.paths())]
    _,lab,src = io.labels()
    a, means = summarize(q,g,lab,src)
    raw, rgb = summarize(qr,gr,lab,src)
    assert a.shape==(3,25,12,12,9)
    print('matched mean MI, by layer', a[...,0].mean((1,3)), flush=True)
    np.savez_compressed(io.OUT/'role_bindingdepth.npz',a=a.mean(3),heads=a.mean(1),
                        means=means.mean(2),raw=raw,rgb=rgb,
                        counts=[len(q),len(g),len(src.unique())],
                        code=io.sha(__file__), wb=io.sha(wb.__file__), nt=io.sha(nt.__file__),
                        ck=io.visual.CHECKPOINT_SHA, ref=io.sha(io.OUT/'native_support.npz'),
                        gpu=t.cuda.get_device_name())


if __name__ == '__main__':
    run()
