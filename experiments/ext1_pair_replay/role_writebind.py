"""Preserve both attention marginals in block 11, then split K and V at the readout."""
from pathlib import Path
from torch.nn import functional as F
from .radial import io, torch as t, np, freeze, metric, normalize, radial, signed_root
from . import role_reindex as re, radial as rd


def independent(a):
    row, col = a.sum(-1, keepdim=True), a.sum(-2, keepdim=True)
    mass = row.sum(-2, keepdim=True)
    return row * (col / mass)


def image_states(reader, paths):
    v = reader.visual
    mean, sd = [t.tensor(u, device='cuda')[:, None, None] for u in (io.CLIP_MEAN, io.CLIP_STD)]
    for rgb in io.threaded_batches(io.Pixels(io.CACHE/'pixels', paths), 64, 2, True):
        x = (rgb.cuda().permute(0, 3, 1, 2).contiguous().float()/255 - mean)/sd
        z = v.conv1(x).flatten(2).transpose(1, 2)
        z = v.ln_pre(t.cat((v.class_embedding.expand(len(z), 1, -1), z), 1)
                     + v.positional_embedding).transpose(0, 1)
        for block in reader.blocks[:-2]:
            z = block(z)
        yield z


def inputs(block, z):
    capture = []
    handle = block.ln_2.register_forward_pre_hook(lambda _, x: capture.append(x[0]))
    try:
        orig = block(z)
    finally:
        handle.remove()
    assert len(capture) == 1
    pre = capture[0]
    att = block.attn
    qkv = F.linear(block.ln_1(z), att.in_proj_weight, att.in_proj_bias)
    q, k, v = [u.transpose(0, 1).reshape(z.size(1), 50, 12, 64).transpose(1, 2).double()
               for u in qkv.chunk(3, dim=-1)]
    a = ((q[:, :, 1:] @ k.mT)/8).softmax(-1)
    obj = (a @ v).transpose(1, 2).flatten(2)
    check = z[1:].double() + F.linear(obj.transpose(0, 1), att.out_proj.weight.double(),
                                      att.out_proj.bias.double())
    err = (pre[1:].double()-check).abs().amax()
    return orig, pre, a[:, :, :, 1:], v[:, :, 1:], err


def read(x, layer, filt):
    u = layer.ln_1(x[1:]).transpose(0, 1)
    a = F.linear(u, filt).transpose(1, 2).softmax(-1)
    val = F.linear(u, layer.attn.in_proj_weight.chunk(3)[2])
    return a, val.reshape(len(u), 49, 12, 64).transpose(1, 2)


def measure(a, null, A, B, V, U):
    p = a.sum((-1, -2))
    mi = (t.special.xlogy(a, a) - t.special.xlogy(a, null)).sum((-1, -2)) / p
    d = lambda b: b.diagonal(dim1=-1, dim2=-2).sum(-1)/p
    tv = (A.double() - B.double()).abs().sum(-1)*.5
    dv = (V.double()-U.double()).square().sum((-1, -2))/V.double().square().sum((-1, -2))
    return t.stack([mi, d(a), d(null), tv, dv.sqrt()], -1).mean(1)


def capture(reader, paths, data, null_fn=independent):
    V, O, op, meta = data
    layer, last = reader.blocks[-2:]
    assert not any(x.requires_grad for x in reader.visual.parameters())
    filt = io.fixed.filters(reader)
    U, B = t.empty_like(V), t.empty_like(O['attention'])
    start, stats, errs = 0, [], []
    for z in image_states(reader, paths):
        orig, pre, a, v, err = inputs(layer, z)
        null = null_fn(a)
        delta = a-null
        d = F.linear((delta@v).transpose(1, 2).flatten(2), layer.attn.out_proj.weight.double())
        # Exactly the same CLS and attention bias. Only patch->patch values are redistributed.
        h = pre.clone()
        h[1:] -= d.transpose(0, 1).float()
        x = h + layer.mlp(layer.ln_2(h))
        A, val = read(orig, last, filt)
        b, u = read(x, last, filt)
        sl = slice(start, start+len(u))
        U[sl], B[sl] = u.cpu(), b.cpu()
        errs.append(t.stack([err, delta.sum(-1).abs().amax(), delta.sum(-2).abs().amax(),
                             d.sum(1).abs().amax(), (A-O['attention'][sl].cuda()).abs().amax(),
                             (val-V[sl].cuda()).abs().amax(), (x[0]-orig[0]).abs().amax()]))
        stats.append(measure(a, null, A, b, val, u))
        start += len(u)
        if start % 8192 == 0:
            print('read', start, t.stack(errs).amax(0).tolist(), flush=True)
    errors = t.stack(errs).amax(0).cpu().numpy()
    values = t.cat(stats).cpu().numpy()
    print('total', start, errors, values.mean(0), flush=True)
    assert start == len(paths) == len(U)
    assert np.all(errors < [1.e-3, 1.e-10, 1.e-10, 1.e-9, 1.e-6, 1.e-6, 1.e-6]), errors
    assert np.isfinite(values).all()
    return (V, O['attention'], U, B, op, meta['sha256']), errors, values


def stream(data, mode, ij, scale):
    V, A, U, B, op, _ = data
    val = V if mode[1] == '1' else U
    att = A if mode[0] == '1' else B
    op = {k:x.double() for k,x in op.items()}
    for i in range(0, len(V), 64):
        sl = slice(i, i+64)
        z = (val[sl].cuda().double()*att[sl].cuda().double()[..., None]).transpose(1, 2).flatten(2)
        m = freeze.linear(z, op)
        u = radial(m)
        yield i, normalize(signed_root(u[:, ij[0], ij[1]])*scale).float()


def setup():
    io.setup()
    t.set_num_threads(2)
    ck = next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    return io.visual.VisualReadouts(ck)


def score(q, g, modes):
    _, lab, src = io.labels()
    y = lab[src]
    ij = t.triu_indices(512, 512, device='cuda')
    sc = (1+(ij[0]!=ij[1]).double()).sqrt()
    bank = t.empty(17100, len(sc), device='cuda')
    rows, errors = [], []
    for mode in modes:
        for i, z in stream(g, mode, ij, sc):
            bank[i:i+len(z)] = z
        assert i+len(z) == 17100
        print(mode, 'gallery ready', flush=True)
        batches = ((i, (u@bank.T).cpu()) for i, u in stream(q, mode, ij, sc))
        sums, err = re.assess(batches, src, lab, y)
        print(mode, sums.sum(0)/np.array([14179, 14179, 2500, 14179, 14179]), flush=True)
        rows.append(sums)
        errors.append(err)
    return dict(sums=rows, err=errors, n=y.bincount().numpy(), modes=modes)


@t.inference_mode()
def run(path=__file__, modes=('00', '11'), null_fn=independent):
    reader = setup()
    records = [capture(reader, paths, freeze.cached(k), null_fn)
               for k, paths in zip(('sketch', 'photo'), io.paths())]
    (q, qe, qs), (g, ge, gs) = records
    results = score(q, g, modes)
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'), **results, sk=q[-1], ph=g[-1],
                        errs=[qe, ge], stats=np.stack([np.quantile(rows,[.1,.5,.9],axis=0)
                                                      for rows in (qs,gs)]),
                        means=[qs.mean(0),gs.mean(0)], ck=io.visual.CHECKPOINT_SHA,
                        code=io.sha(path), body=io.sha(__file__), freeze=io.sha(freeze.__file__),
                        ev=io.sha(metric.evaluate.__file__), re=io.sha(re.__file__),
                        rad=io.sha(rd.__file__), fixed=io.sha(io.fixed.__file__), gpu=t.cuda.get_device_name())


if __name__ == '__main__':
    run()
