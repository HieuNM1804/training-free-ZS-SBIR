"""Single posterior representation, with a fixed reference measure on text events."""
from pathlib import Path
import json,sys
from . import native_ties as nt
from .radial import torch,np,io,metric

def bank(c):
    tok=io.ROOT/'experiments/fixed_prefix_routing/tokens.json'
    ids=Path(__file__).with_name('native_ids.npy')
    assert io.sha(tok)=='9be56b19c167517729e9445c31ff8a3379ef49d1af52447b86647fb4b82cc8b4'
    assert io.sha(ids)=='d2dd8ee0a356e15508aefda8614d0f7ea5b34a4cab2d8b91d4727fcfb7dedb66'
    old={tuple(row[5:-2]) for row in json.loads(tok.read_bytes())['ids'][0] if len(row)==8}
    extra=torch.tensor([(int(v),) not in old for v in np.load(ids)])
    T=torch.cat([c['W'],c['N'][:,extra]],1).cuda();n=c['W'].size(1)
    assert (n,T.size(1))==(601,33121)
    mu=T.new_ones(T.size(1));mu[:n]/=2*n;mu[n:]/=2*(len(mu)-n)
    assert abs(mu.sum().item()-1)<1e-6
    return T,mu

def embed(v,t,mu,control):
    z=torch.empty(len(v),len(t),device=v.device)
    log=mu.log();scale=(mu.min()/mu).sqrt()
    for l in range(0,len(v),512):
        p=(100*(v[l:l+512]@t.T)+log).softmax(1)
        z[l:l+512]=p if control else p*scale
    return z

@torch.inference_mode()
def run(control):
    io.setup();torch.set_num_threads(3);r,c=nt.cached()
    T,mu=bank(c)
    Q=embed(c['q'].cuda(),T[0],mu,control);G=embed(c['g'].cuda(),T[1],mu,control)
    for key,V,t in [('q',Q,T[0]),('g',G,T[1])]:
        torch.testing.assert_close(V[:1],embed(c[key][:1].cuda(),t,mu,control),atol=1e-5,rtol=1e-4)
    # All labels enter after the last feature is computed.
    g=torch.from_numpy(r['g']);s=torch.from_numpy(r['s']);y=g[s];gd=g.cuda()
    rows=[]
    for l in range(0,len(Q),64):
        sl=slice(l,l+64);v=Q[sl]@G.T
        assert v.min()>=0 and v.max()<=1.00001
        u=nt.bounds(v,gd==y[sl,None].cuda())
        z=metric.evaluate.batched_metrics(v.cpu(),y[sl],g,0,100)
        if l%4096==0:
            a=metric.metrics.evaluate_batch(list(zip(v.cpu(),y[sl],strict=True)),g,0,100)
            torch.testing.assert_close(z,a,atol=1e-6,rtol=0)
            print(l,flush=True)
        rows.append(torch.cat((z.double(),u.cpu()),1))
    out=torch.cat(rows).numpy();print(control,out.mean(0),flush=True)
    name='refine_control' if control else 'refine_measure'
    np.savez_compressed(io.OUT/(name+'.npz'),x=out,control=control,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),ev=io.sha(metric.evaluate.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run(False)
