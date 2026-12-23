"""Estimate the role of within-image spatially constant values before attention."""
from .radial import io,torch,np,freeze,normalize,signed_root,radial,extract
from . import role_coaddress as co,radial as rd

def decompose(role,ix,sc,kind,errors,energy):
    V,O,op,meta=freeze.cached(role);op={k:x.double() for k,x in op.items()}
    energy_rows=[];errs=[]
    for l in range(0,len(V),64):
        sl=slice(l,l+64);A=O['attention'][sl].cuda().double();v=V[sl].cuda().double()
        def read(x):return freeze.linear((x*A[...,None]).transpose(1,2).flatten(2),op)
        m=v.mean(2,keepdim=True);z=read(v);u=read(m);d=read(v-m)
        errs.append((z-u-d).abs().max())
        def norm2(t):return t.square().sum((1,2))
        energy_rows.append(torch.stack([norm2(u),norm2(d),2*(u*d).sum((1,2))],1)/norm2(z)[:,None])
        t=radial(u if kind=='U' else d)
        yield l,normalize(signed_root(t[:,ix[0],ix[1]])*sc).float(),meta['sha256']
    errors.append(torch.stack(errs).max().item());energy.append(torch.cat(energy_rows).mean(0).cpu().numpy())

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);values=[];refs=[];errors=[];energy=[];ids=[]
    ix=torch.triu_indices(512,512,device='cuda');sc=(1+(ix[0]!=ix[1]).double()).sqrt()
    bank=torch.empty((17100,len(sc)),dtype=torch.float32,device='cuda')
    for tag in 'RUD':
        def stream(role):
            if tag=='R':
                for l,_,x,h in extract(role,ix,sc,'R'):yield l,x,h
            else:yield from decompose(role,ix,sc,tag,errors,energy)
        for l,x,ph in stream('photo'):bank[l:l+len(x)]=x
        assert l+len(x)==17100;print('gallery',tag,flush=True)
        rows=[]
        for _,x,sk in stream('sketch'):rows.append((x@bank.T).cpu())
        ids.append([sk,ph]);scores=torch.cat(rows);del rows
        assert len(scores)==14179;co.analyze(scores,tag,values,refs);del scores
    assert max(errors)<1e-9
    np.savez_compressed(io.OUT/'role_carrier.npz',a=np.stack(values),ids=np.array(ids),energy=np.stack(energy),err=errors,code=io.sha(__file__),co=io.sha(co.__file__),rad=io.sha(rd.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
