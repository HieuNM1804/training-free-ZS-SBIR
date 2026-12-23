"""Probe the identical V intervention on the native attention and z readout."""
from torch.nn import functional as F
from .role_energyclamp import wb, t, np, io, freeze, bisect, assess, save
from . import native_ties as nt, refine_measure as rm


@t.inference_mode()
def run():
    reader = wb.setup()
    root, c = nt.cached()
    T, mu = rm.bank(c)
    v, last = reader.visual, reader.blocks[-1]
    G = rm.embed(c['g'].cuda(),T[1],mu,False)
    assert len(G)==17100 and not any(p.requires_grad for p in v.parameters())
    V, _, _, meta = freeze.cached('sketch')
    ph = freeze.cached('photo')[3]['sha256']
    errors, ratios, outputs, count, j, checks = [], [], [], 0, 0, []
    for z in wb.image_states(reader, io.paths()[0]):
        z = reader.blocks[-2](z)
        # Observe the unmodified input to LN2 before replacing only the patch value contribution.
        pre = []
        handle = last.ln_2.register_forward_pre_hook(lambda layer,x:pre.append(x[0][0].clone()))
        try:
            original = last(z)[0]
        finally:
            handle.remove()
        x = pre[0]
        n = len(x)
        sl = slice(j,j+n)
        base = F.normalize(v.ln_post(original)@v.proj,dim=-1)
        assert t.equal(base,c['q'][sl].cuda())
        y = last.ln_1(z)
        att = last.attn
        inp = F.linear(y,att.in_proj_weight,att.in_proj_bias)
        Q,K,val = [b.transpose(0,1).reshape(n,50,12,64).transpose(1,2) for b in inp.chunk(3,dim=-1)]
        a = ((Q[:,:,:1]@K.mT)/8).softmax(-1)
        check = z[0] + att.out_proj((a@val).flatten(1))
        old = V[sl].cuda().double()
        new, rho, m, err = bisect(old)
        errors.append(err)
        ratios.append(rho)
        count += int(m.item())
        update = F.linear((a[...,1:].double()@(new-old)).flatten(1),att.out_proj.weight.double())
        replaced = x+update.float()
        # Direct control with bias, leaving the self edge unchanged.
        vals = val.clone()
        vals[:,:,1:] += (new-old).float()
        direct = z[0]+att.out_proj((a@vals).flatten(1))
        checks.append(t.stack([(x-check).abs().max(), (direct-replaced).abs().max(),
                              (val[:,:,1:]-old.float()-att.in_proj_bias.chunk(3)[2].view(1,12,1,64)).abs().max()]))
        h = replaced + last.mlp(last.ln_2(replaced))
        outputs.append(F.normalize(v.ln_post(h)@v.proj, dim=-1))
        j += n
        if j%4096==0 or j==len(V):
            print(j,t.stack(checks).amax(0).tolist(),flush=True)
    e = t.stack(checks).amax(0).cpu().numpy()
    assert j==14179 and e.max()<5.e-5
    Q = rm.embed(t.cat(outputs), T[0],mu,False)
    rows = ((l,(Q[l:l+64]@G.T).cpu()) for l in range(0,len(Q),64))
    a,err = assess(rows)
    save(__file__,a,err,meta['sha256'],ph,ratios,errors,count,checks=e,rm=io.sha(rm.__file__),
         nt=io.sha(nt.__file__),ref=io.sha(io.OUT/'native_support.npz'))


if __name__=='__main__':
    run()
