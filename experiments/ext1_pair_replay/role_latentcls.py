"""Class token readout conditional on a latent address. One forward, no sampled token."""
from pathlib import Path
import numpy as np
import torch as t
from torch.nn import functional as F


def conditional_states(x, a, v, out_weight):
    """x [B,D], a [B,H,I], v [B,H,I,d]. Values include per-head bias."""
    u = a.unsqueeze(-2) @ v
    p = a.mean(1)
    weights = a / a.sum(1,keepdim=True)
    update = (weights[...,None]*(v-u)).transpose(1,2).flatten(2)
    return p, x[:,None]+F.linear(update,out_weight)


def posterior(reader, table, mu, states, mass):
    last = reader.blocks[-1]
    v = reader.visual
    h = states + last.mlp(last.ln_2(states))
    y = F.normalize(v.ln_post(h) @ v.proj, dim=-1)
    p = (100*(y@table.T) + mu.log()).softmax(-1)
    entropy = lambda v: -t.special.xlogy(v,v).sum(-1)
    m = (mass[:,None]@p).squeeze(1)
    js = entropy(m)-(mass*entropy(p)).sum(-1)
    return m, js


def stream(reader, paths, frozen, table, mu):
    from .radial import io
    from . import refine_measure as rm
    v = reader.visual
    last = reader.blocks[-1]
    obs = []
    hook = last.ln_2.register_forward_pre_hook(lambda layer,args:obs.append(args[0][0].clone()))
    mean,sd = [t.tensor(u,device='cuda')[:,None,None] for u in (io.CLIP_MEAN,io.CLIP_STD)]
    result = t.empty(len(paths),len(mu),dtype=t.float32)
    pos = 0
    errors, data = [], []
    for rgb in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
        im = rgb.cuda().permute(0,3,1,2).contiguous().float()/255
        z = v.conv1((im-mean)/sd).flatten(2).transpose(1,2)
        z = v.ln_pre(t.cat((v.class_embedding.expand(len(z),1,-1),z),1)
                     + v.positional_embedding).transpose(0,1)
        for block in reader.blocks[:-1]:
            z = block(z)
        h = last(z)[0]
        assert len(obs)==1
        x = obs.pop()
        y = F.normalize(v.ln_post(h) @ v.proj,dim=-1)
        sl = slice(pos,pos+len(y))
        assert t.equal(y, frozen[sl].cuda())
        att = last.attn
        inp = F.linear(last.ln_1(z), att.in_proj_weight, att.in_proj_bias)
        Q,K,V = [r.transpose(0,1).reshape(len(y),50,12,64).transpose(1,2)
                 for r in inp.chunk(3,dim=-1)]
        a = ((Q[:,:,:1] @ K.mT).squeeze(2)/8).softmax(-1)
        recon = z[0] + att.out_proj((a.unsqueeze(-2)@V).flatten(1))
        p,states = conditional_states(x,a,V,att.out_proj.weight)
        err = ((p[:,None]@states).squeeze(1)-x).abs().amax()
        old = rm.embed(y,table,mu,True)
        m,js = posterior(reader,table,mu,states,p)
        obs.clear()
        errors.append(t.stack([(recon-x).abs().amax(),err,(m.sum(1)-1).abs().amax()]))
        if pos==0:
            one, _ = posterior(reader,table,mu,states[:1],p[:1]);obs.clear()
            t.testing.assert_close(one,m[:1],atol=1e-5,rtol=2e-4)
        result[sl] = m.cpu()
        data.append(t.stack([.5*(m-old).abs().sum(1), js,
                             (m.argmax(1)!=old.argmax(1)).float()],1).cpu())
        pos += len(y)
        if pos%4096==0:
            print('read',pos,flush=True)
    hook.remove()
    err = t.stack(errors).max(0).values.cpu().numpy()
    assert pos==len(paths) and np.all(err < [5.e-5,5.e-5,3.e-6]),err
    print('read',pos,err,flush=True)
    return result,t.cat(data).numpy(),err


def encode(m, frozen, table, mu, method):
    from . import refine_measure as rm
    if method=='z':
        return rm.embed(frozen.cuda(),table,mu,False)
    z = m.cuda()
    if method=='order':
        for l in range(0,len(m),128):
            sl = slice(l,l+128)
            orig = rm.embed(frozen[sl].cuda(),table,mu,True)
            for s in (slice(0,601),slice(601,None)):
                r = orig[:,s].argsort(dim=1,descending=True,stable=True)
                ordered = z[sl,s].sort(1,descending=True).values
                z[sl,s].scatter_(1,r,ordered)
    else:
        assert method=='latent'
    assert (z.sum(1)-1).abs().max()<4.e-6
    z *= (mu.min()/mu).sqrt()
    return z


@t.inference_mode()
def run():
    from .radial import io, metric
    from . import native_ties as nt, refine_measure as rm, role_secant as se
    io.setup()
    t.set_num_threads(3)
    r,c = nt.cached()
    T,mu = rm.bank(c)
    ck = next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck']
    reader = io.visual.VisualReadouts(ck)
    assert not any(p.requires_grad for p in reader.visual.parameters())
    q,g = io.paths()
    Q,qs,qe = stream(reader,q,c['q'],T[0],mu)
    G,gs,ge = stream(reader,g,c['g'],T[1],mu)
    rows,extra = [],[]
    _,labels,s = io.labels()
    y = labels[s].long()
    for name in ['z','latent','order']:
        x = encode(Q,c['q'],T[0],mu,name)
        v = encode(G,c['g'],T[1],mu,name)
        scores = t.cat([(b@v.T).cpu() for b in x.split(64)])
        del x,v
        assert scores.shape==(14179,17100) and scores.min()>=0 and scores.max()<=1
        rows.append(se.assess(scores,name))
        vals = []
        for l in range(0,len(y),64):
            sl = slice(l,l+64)
            a = metric.evaluate.batched_metrics(scores[sl],y[sl],labels,200,200)
            b = metric.metrics.evaluate_batch([(scores[sl][-1],y[sl][-1])],labels,200,200)
            assert (a[-1]-b[0]).abs().max()<1e-6
            vals.append(a.double())
        extra.append(t.zeros(25,2,dtype=t.double).index_add_(0,y,t.cat(vals)).numpy())
        del scores
    np.savez_compressed(io.OUT/'role_latentcls.npz',a=rows,extra=extra,errors=[qe,ge],
                        stats=[u.mean(0,dtype=np.float64) for u in (qs,gs)],
                        ck=io.sha(ck),ev=io.sha(metric.evaluate.__file__),ref=io.sha(io.OUT/'native_support.npz'),
                        gpu=t.cuda.get_device_name(),code=io.sha(__file__),sec=io.sha(se.__file__),rm=io.sha(rm.__file__))


if __name__=='__main__':
    run()
