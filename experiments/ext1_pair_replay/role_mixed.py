"""Mixed and self terms of the Ext-1 radial moment, with the same normalizer."""
from .radial import io,torch,np,freeze,normalize,signed_root,radial
from . import role_secant as se,radial as rd

def stream(role,ix,sc,kind,errors):
    V,O,op,meta=freeze.cached(role);op={k:x.double() for k,x in op.items()}
    errs=[]
    for l in range(0,len(V),64):
        sl=slice(l,l+64);att=O['attention'][sl].cuda().double();v=V[sl].cuda().double()
        def read(x):return freeze.linear((x*att[...,None]).transpose(1,2).flatten(2),op)
        m=v.mean(2,keepdim=True);z=read(v);den=z.norm(dim=2,keepdim=True).sqrt()
        assert den.min()>0
        u=read(m)/den;d=read(v-m)/den
        a=d.mT@d;b=u.mT@u;x=u.mT@d;x=x+x.mT
        errs.append((a+b+x-radial(z)).abs().amax())
        t={'A':a,'AB':a+b,'AX':a+x}[kind]
        yield l,normalize(signed_root(t[:,ix[0],ix[1]])*sc).float(),meta['sha256']
    errors.append(torch.stack(errs).max().item())

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);values=[];errors=[];ids=[]
    ix=torch.triu_indices(512,512,device='cuda');sc=(1+(ix[0]!=ix[1]).double()).sqrt()
    bank=torch.empty((17100,len(sc)),dtype=torch.float32,device='cuda')
    for tag in ['A','AB','AX']:
        for l,x,ph in stream('photo',ix,sc,tag,errors):bank[l:l+len(x)]=x
        assert l+len(x)==17100;print('gallery',tag,flush=True)
        rows=[]
        for _,x,sk in stream('sketch',ix,sc,tag,errors):rows.append((x@bank.T).cpu())
        ids.append([sk,ph]);scores=torch.cat(rows);del rows
        assert len(scores)==14179 and scores.isfinite().all()
        values.append(se.assess(scores,tag));del scores
    assert max(errors)<1e-9
    np.savez_compressed(io.OUT/'role_mixed.npz',a=np.stack(values),ids=np.array(ids),err=errors,code=io.sha(__file__),sec=io.sha(se.__file__),rad=io.sha(rd.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
