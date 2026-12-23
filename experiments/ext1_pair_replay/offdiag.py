"""Ext-1 diagnostic. Does full-channel reading retain evidence outside m,a?"""
import numpy as np,torch
from torch.nn.functional import normalize
from .head_pairs import io,freeze

@torch.inference_mode()
def run():
    io.setup();_,gl,src=io.labels();ids=src.unique();idx=torch.searchsorted(ids,src)
    assert torch.equal(ids[idx],src);cl=gl[ids].cuda();rng=np.random.default_rng(42)
    xy=np.sort(abs(np.indices((7,7)).reshape(2,49)-3),axis=0)
    orbit=np.unique(xy[0]*4+xy[1],return_inverse=True)[1]
    M=torch.as_tensor(np.eye(10)[orbit],device='cuda');W=(M/M.sum(0))@M.T
    inv=orbit.argsort(kind='stable').argsort();parts=[];hashes=[];err=0.
    for role in ['sketch','photo']:
        V,old,op,log=freeze.cached(role);hashes.append(log['sha256']);xx=[]
        op={k:t.double() for k,t in op.items()}
        for j in range(0,len(V),128):
            sl=slice(j,j+128);a=old['attention'][sl].cuda().double();val=V[sl].cuda().double()
            v=freeze.linear(val.transpose(1,2).flatten(2),op)
            u=normalize(freeze.pool(val,a,op));m=normalize((a.mean(1,True)@v).squeeze(1))
            err=max(err,(u-old['visual'][sl].cuda()).abs().max().item())
            e=normalize(m-(m*u).sum(1,True)*u);basis=torch.stack([e,u],2)
            perm=(orbit+rng.random((len(a),49))).argsort(axis=1)[:,inv]
            assert (orbit[perm]==orbit).all()
            shuffled=a.gather(2,torch.as_tensor(perm,device='cuda')[:,None].expand_as(a))
            def outside(w):
                z=w@v;z=z-z.mean(1,True);z=z-(z@basis)@basis.transpose(1,2)
                assert (z@basis).abs().max()<1e-8
                return normalize(z.flatten(1))
            xx.append(torch.cat([u,outside(a),outside(a@W),outside(shuffled)],1))
        X=torch.cat(xx)
        if role=='sketch':
            q=X.new_zeros(len(ids),X.size(1)).index_add_(0,idx.cuda(),X)/idx.bincount().cuda()[:,None]
            X=q
        else:X=X[ids.cuda()]
        parts.append(X.split([512,6144,6144,6144],1))
    same=cl[:,None]==cl;other=same&~torch.eye(len(ids),device='cuda',dtype=torch.bool)
    assert (other.sum(1)==99).all() and err<1e-5
    pairs=list(zip(*parts));pairs.append((parts[0][1],parts[1][1].view(len(ids),12,512).roll(1,1).flatten(1)))
    rows=[]
    for q,p in pairs:
        scores=q@p.T;match=scores.diagonal();peer=(scores*other).sum(1)/99
        gap=match[:,None]-scores;pair=((gap+gap.T).sign()+1)*.5
        vals=torch.stack([match-peer,peer-(scores*~same).sum(1)/(len(ids)-100),(pair*other).sum(1)/99],1)
        rows.append(torch.stack([vals[cl==k].mean(0) for k in range(25)]))
    x=torch.stack(rows).cpu().numpy();print(x.mean(1))
    np.savez_compressed(io.OUT/'offdiag.npz',x=x,cache=hashes,err=err,code=io.sha(__file__),ref=io.sha(io.OUT/'assignment.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
