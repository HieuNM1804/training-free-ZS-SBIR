"""Ext-1 only. Compare linear and lifted probes on identical patch positions."""
from . import radial as rr
from .radial import io,freeze,torch,np,normalize,signed_root
from torch.nn import functional as F

def messages(val,a,op):
    return freeze.linear((val.double()*a.double()[...,None]).transpose(1,2).flatten(2),op)

def descriptors(z,ij,scale):
    t=rr.radial(z)[:,ij[0],ij[1]]
    return torch.stack([normalize(t*scale),normalize(signed_root(t)*scale)])

@torch.inference_mode()
def run():
    io.setup();_,gl,src=io.labels();gl=gl.cuda();src=src.cuda();y=gl[src]
    ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    v,o,op,pm=freeze.cached('photo');op={k:t.double() for k,t in op.items()}
    g=o['visual'].cuda().double();proto=torch.stack([g[gl==c].mean(0) for c in range(25)])
    h=torch.zeros((2,25,len(scale)),device='cuda',dtype=torch.double)
    for l in range(0,len(v),64):
        sl=slice(l,l+64);z=messages(v[sl].cuda(),o['attention'][sl].cuda(),op)
        a=descriptors(z,ij,scale)
        if l==0:
            flip=z.clone();flip[:,::2]*=-1
            torch.testing.assert_close(descriptors(flip,ij,scale),a,rtol=0,atol=1e-12)
        h+=F.one_hot(gl[sl],25).double().T@a
    h/=gl.bincount()[None,:,None];del v,o,z,a,flip
    v,o,op,sm=freeze.cached('sketch');dop={k:t.double() for k,t in op.items()}
    U=[];masks=[];Z=[];err=0.
    for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',io.paths()[0]),64,2,True)):
        sl=slice(64*j,64*j+len(b));a=o['attention'][sl].cuda();V=v[sl].cuda()
        patch=b.cuda().reshape(len(b),7,32,7,32,3).transpose(2,3).reshape(len(b),49,-1)
        lo=patch.amin(2);hi=patch.amax(2);masks.append(torch.stack([lo==255,hi>lo],1))
        r=freeze.linear(V.transpose(1,2).flatten(2),op)
        U.append((normalize(r,dim=-1).double()@proto.T).float())
        z=messages(V,a,dop);Z.append(z)
        err=max(err,(normalize(z.sum(1))-o['visual'][sl].cuda()).abs().max().item())

    assert err<1e-5 and len(y)==sum(map(len,Z))
    full=torch.cat(Z);del Z
    before=torch.cat(U);white_ink=torch.cat(masks)
    pairs=torch.triu(src[:,None]==src[None,:],diagonal=1).nonzero();assert len(pairs)==35852
    masks=white_ink[pairs[:,0]]&white_ink[pairs[:,1]];cnt=masks.sum(2)
    delta=[];wins=[];print('message check',err,flush=True)
    for l in range(0,len(pairs),24):
        sl=slice(l,l+24);ids=pairs[sl];n=len(ids);pos=masks[sl].double()
        z=full[ids];U0=torch.einsum('bkp,bipc->bkic',pos,before[ids].double())
        A=torch.einsum('bkp,bipc->bkic',pos,normalize(z,dim=-1)@proto.T)
        L=torch.einsum('bkp,bipd->bkid',pos,z)@proto.T
        masked=(pos[:,:,None,:,None]*z[:,None]).reshape(n*4,49,512)
        V=(descriptors(masked,ij,scale)@h.mT).reshape(2,n,2,2,25)
        a=torch.stack([U0,A,L,V[0],V[1]],3)
        true=y[ids[:,0]];inc=torch.arange(25,device='cuda')[None,:]!=true[:,None]
        neg=a.movedim(-1,1)[inc].reshape(n,24,2,2,5).movedim(1,-1)
        x0=neg[...,None];x1=neg[...,None,:]
        r=2*(x0>x1).sum(-1)+(x0==x1).sum(-1)-1
        delta.append((r[:,:,0]-r[:,:,1]).to(torch.int8))
        wins.append((a.argmax(-1)==true[:,None,None,None]).byte())
        if l%6144==0:print('pairs',l,flush=True)
    np.savez_compressed(io.OUT/'paired_lift.npz',pairs=pairs.cpu().numpy(),cnt=cnt.cpu().numpy(),dx=torch.cat(delta).cpu().numpy(),wins=torch.cat(wins).cpu().numpy(),y=y.cpu().numpy(),err=err,code=io.sha(__file__),base=io.sha(rr.__file__),sketch=sm['sha256'],photo=pm['sha256'],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
