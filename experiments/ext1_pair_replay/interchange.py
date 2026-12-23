from . import radial as rr
from .radial import io,freeze,torch,np,normalize,signed_root,extract
from scipy.optimize import linear_sum_assignment

def loss(score,g,c):
    s=((score.cpu()+1)*.5).clamp(min=torch.finfo(score.dtype).eps,max=1.)
    o=s.topk(len(g),1,sorted=True).indices
    lab=g[o];hit=(lab==c[:,None]);m=hit.sum(1,keepdim=True)
    ramp=torch.arange(1,len(g)+1,dtype=torch.double)
    w=(hit.double()/m/ramp).flip(1).cumsum(1).flip(1)*~hit
    z=w.new_zeros(len(c),25).scatter_add_(1,lab.long(),w)
    ap=(hit*hit.cumsum(1)/ramp).sum(1)/m[:,0]
    assert (z.sum(1)+ap-1).abs().max()<1e-10
    return z

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);_,g,s=io.labels();y=g[s]
    a=io.OUT/'paired_rivals.npz';b=io.OUT/'radial_loss.npz'
    ref=np.load(a);raw=torch.tensor(np.load(b)['x']);n=g.bincount().numpy()
    assert np.array_equal(s.numpy(),ref['s']) and np.array_equal(g.numpy(),ref['g'])
    neg=np.arange(25)!=y.numpy()[:,None]
    h=ref['count'][:,2]/(n[y.numpy(),None]*n[None,:]);z=h[neg].reshape(len(y),24)
    rank=np.zeros_like(h);rank[neg]=(((z[:,:,None]>z[:,None,:]).sum(2)+.5*((z[:,:,None]==z[:,None,:]).sum(2)-1))/23).ravel()
    rank=torch.from_numpy(rank)
    pairs=torch.triu(s.cuda()[:,None]==s.cuda()[None,:],1).nonzero().cpu()
    assert len(pairs)==35852 and len(y)==14179
    ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    bank=torch.empty((len(g),len(scale)),device='cuda')
    for l,_,z,ph in extract('photo',ij,scale,'R'):bank[l:l+len(z)]=z
    v,o,op,sm=freeze.cached('sketch');op={k:t.double() for k,t in op.items()}
    dat=[];costs=[];err=0.;n0=0
    # Keep the two baseline replays at the original batch size. Only group
    # hybrid queries for the matrix multiply. Verify their AP error separately.
    from concurrent.futures import ThreadPoolExecutor
    executor=ThreadPoolExecutor(max_workers=1)
    @torch.inference_mode()
    def aggregate(scores,ix):
        i,j=ix.T
        f=loss(scores,g,y[i].repeat(12)).reshape(12,len(i),25)
        err=max((raw[i]-f[0]).abs().max().item(),(raw[j]-f[-1]).abs().max().item())
        t=f.sum(-1);dh=(rank[i]-rank[j])*.5
        entries=torch.stack([1-t,(f/t[...,None]*dh[None]).sum(-1)],-1)
        slots=[0,0,1,1,2,3,4,5,6,7,8,9,10,10,11,11]
        return entries[slots].transpose(0,1).reshape(len(i),8,2,2),err
    future=None
    meta=dict(code=io.sha(__file__),base=io.sha(rr.__file__),rivals=io.sha(a),loss=io.sha(b),photo=ph,sketch=sm['sha256'],gpu=torch.cuda.get_device_name())
    restore=io.OUT/'interchange.partial.npz'
    if restore.exists():
        saved=np.load(restore)
        for k,h in meta.items():assert saved[k]==h
        dat=[torch.from_numpy(saved['x'])];costs=[saved['cost']];n0=len(dat[0]);err=float(saved['err'])
        assert n0%2048==0 and np.array_equal(saved['pairs'],pairs[:n0].numpy())
    def checkpoint():
        tmp=io.OUT/'interchange.tmp.npz'
        np.savez_compressed(tmp,x=torch.cat(dat).numpy(),cost=np.concatenate(costs),pairs=pairs[:n0].numpy(),err=err,**meta)
        tmp.replace(restore)
    init=n0
    for ix in pairs[init:].split(64):
        i,j=ix.T;V=v[ix.T].cuda().double();A=o['attention'][ix.T].cuda().double()
        U=V.mean(3,keepdim=True);D=V-U
        W=D.transpose(2,3).flatten(3);cost=torch.cdist(W[0],W[1]).square().cpu().numpy()
        pi=np.stack([linear_sum_assignment(c)[1] for c in cost]);ii=np.arange(49)
        assert (np.sort(pi)==ii).all()
        costs.append(np.stack([cost[:,ii,ii].sum(1),cost[np.arange(len(pi))[:,None],ii,pi].sum(1)],1))
        maps=torch.from_numpy(np.stack([pi,pi.argsort(1)])).cuda()
        cols=[];dh=(rank[i]-rank[j])*.5
        for role in range(8):
            u,d,e=role&1,(role>>1)&1,role>>2
            for match in range(1+(d!=e)):
                T=D[d]
                if match:T=T.gather(2,maps[e,:,None,:,None].expand_as(T))
                z=freeze.linear(((U[u]+T)*A[e,...,None]).transpose(1,2).flatten(2),op)
                q=normalize(signed_root(rr.radial(z)[:,ij[0],ij[1]])*scale).float()
                cols.append(q)
        scores=[cols[0]@bank.T,torch.cat(cols[1:6])@bank.T,torch.cat(cols[6:11])@bank.T,cols[11]@bank.T]
        if n0==init:
            one=loss((cols[1]@bank.T).cpu(),g,y[i])
            other=loss(scores[1][:len(i)].cpu(),g,y[i])
            print('batch AP max',abs(one.sum(1)-other.sum(1)).max().item(),flush=True)
        scores=torch.cat(scores).cpu()
        if future is not None:
            part,e=future.result();dat.append(part);err=max(err,e)
        future=executor.submit(aggregate,scores,ix)
        n0+=len(i)
        if n0%2048==0 or n0==len(pairs) or n0==init+64:
            part,e=future.result();dat.append(part);err=max(err,e);future=None
            print(n0,err,flush=True)
            if n0%2048==0:checkpoint()
    executor.shutdown()
    out=torch.cat(dat);assert out.isfinite().all() and len(out)==len(pairs)
    np.savez_compressed(io.OUT/'interchange.npz',x=out.numpy(),cost=np.concatenate(costs),pairs=pairs.numpy(),err=err,**meta)
    print('done',out.shape,err,flush=True)
if __name__=='__main__':run()
