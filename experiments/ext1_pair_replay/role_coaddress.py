"""Disentangle cross-head spatial covariance in the frozen radial descriptor."""
from .radial import io,torch,np,freeze,normalize,signed_root,radial,extract
from . import role_secant as se, radial as rd

def decompose(role,ix,sc,errors):
    V,O,op,meta=freeze.cached(role);op={k:x.double() for k,x in op.items()}
    W=freeze.linear(torch.eye(768,device='cuda',dtype=torch.double),op).reshape(12,64,512)
    for l in range(0,len(V),64):
        sl=slice(l,l+64);A=O['attention'][sl].cuda().double();v=V[sl].cuda().double()*A[...,None]
        Z=freeze.linear(v.transpose(1,2).flatten(2),op)
        norm=Z.norm(dim=2);den=torch.where(norm>0,norm,1).sqrt()
        u=(v/den[:,None,:,None])@W
        total=radial(Z);s=u.sum(1);m=s.mean(1,keepdim=True)
        # E over independently permuted patch addresses, without generating any views.
        dev=(u-u.mean(2,keepdim=True)).flatten(1,2)
        N=dev.mT@dev+s.size(1)*(m.mT@m)
        C=total-N
        if l==0:
            torch.testing.assert_close(s,Z/den[:,:,None],atol=1e-11,rtol=1e-10)
            test=u[:1]-u[:1].mean(2,keepdim=True);cross=torch.zeros_like(C[:1])
            for i in range(12):cross+=test[:,i].mT@(test.sum(1)-test[:,i])
            err=(C[:1]-cross).abs().max().item();errors.append(err);assert err<1e-9
        def encode(z):return normalize(signed_root(z[:,ix[0],ix[1]])*sc).float()
        yield l,encode(N),encode(C)

def analyze(S,tag,values,refs):
    assert S.isfinite().all();values.append(se.assess(S,tag))
    _,g,s=io.labels();n=torch.bincount(s)[s].double()
    bias=torch.zeros(len(g),dtype=torch.double)
    for l in range(0,len(S),128):
        sl=slice(l,l+128);bias+=(S[sl].double()/n[sl,None]).sum(0)/2500
    refs.append(bias.numpy());shifted=S-bias.float();assert shifted.abs().max()<1
    values.append(se.assess(shifted,tag+' diagnostic'))

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);values=[];refs=[];errors=[]
    ix=torch.triu_indices(512,512,device='cuda');sc=(1+(ix[0]!=ix[1]).double()).sqrt()
    bank=torch.empty((17100,len(sc)),dtype=torch.float32,device='cuda')
    for j,tag in enumerate('RNC'):
        def stream(role):
            if not j:
                for l,_,x,_ in extract(role,ix,sc,'R'):yield l,x
            else:
                for row in decompose(role,ix,sc,errors):yield row[0],row[j]
        for l,x in stream('photo'):bank[l:l+len(x)]=x
        assert l+len(x)==17100;print('gallery',tag,flush=True)
        scores=torch.cat([(x@bank.T).cpu() for _,x in stream('sketch')]);assert len(scores)==14179
        analyze(scores,tag,values,refs);del scores
    _,g,_=io.labels();ref=np.stack(refs,axis=1);mom=[]
    for k in range(25):
        x=ref[g.numpy()==k];H=np.column_stack([np.ones(len(x)),x]);mom.append(H.T@H)
    np.savez_compressed(io.OUT/'role_coaddress.npz',a=np.stack(values),mom=np.stack(mom),err=errors,code=io.sha(__file__),sec=io.sha(se.__file__),rad=io.sha(rd.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
