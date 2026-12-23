from .tied_exact import io,freeze,torch,np,normalize,score
@torch.inference_mode()
def run():
    io.setup();prev=np.load(io.OUT/'crossover.npz')['x']
    v,o,op,meta=freeze.cached('sketch');P=freeze.source('photo')[0]['visual'].cuda().double()
    _,gl,src=io.labels();Y=gl[src];lab=gl.cuda();ref=np.load(io.OUT/'single_ray.npz')['x'];err=0.
    vals=[];words=[];metrics=[];ranks=torch.arange(1,len(P)+1,dtype=torch.float64,device='cuda')
    for l in range(0,len(v),64):
        sl=slice(l,l+64);a=o['attention'][sl].cuda();b=a.mean(1);y=Y[sl];t=v[sl].cuda()
        def msg(t):return freeze.linear(t.transpose(1,2).flatten(2),op).double()
        M=msg(t*a[...,None]);U=msg(t);F=normalize(M.sum(1))
        err=max(err,(F-o['visual'][sl].cuda()).abs().max().item())
        def ap(x):
            idx=(x@P.T).argsort(dim=2,descending=True,stable=True)
            h=lab[idx]==y.cuda()[:,None,None]
            return (h.cumsum(2)/ranks*h).sum(2)/h.sum(2)
        um=normalize(U,dim=-1);mm=normalize(M,dim=-1)
        Us=U*b[...,None];mix=um*M.norm(dim=2,keepdim=True);other=mm*Us.norm(dim=2,keepdim=True)
        base=M.sum(1);changed=normalize(base[:,None]+(mix-M),dim=2)
        vals0=torch.cat([ap(q) for q in changed.split(7,1)],1);f=ap(F[:,None])
        A=torch.from_numpy(prev[sl]).cuda();B=torch.from_numpy(ref[sl,147:196]).cuda()
        select=lambda h:torch.where(h[:,:,None],mix,M).sum(1)
        variants=[Us.sum(1),mix.sum(1),other.sum(1),base,select(A>B),select(vals0>f)]
        metrics.append(torch.stack([score.evaluate.batched_metrics((normalize(w.float())@P.float().T).cpu(),y,gl,0,100) for w in variants],1))
        vals.append(torch.cat([f,vals0],1).cpu())
        if l%2048==0:print(l,err,flush=True)
    assert err<1e-5
    np.savez_compressed(io.OUT/'context_flip.npz',x=torch.cat(vals).numpy(),metrics=torch.cat(metrics).numpy(),code=io.sha(__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name(),err=err,evaluator=io.sha(score.evaluate.__file__))
if __name__=='__main__':run()