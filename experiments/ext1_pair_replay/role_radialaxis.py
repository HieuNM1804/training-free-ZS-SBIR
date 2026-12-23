"""Diagnostic of a common preference in the radial patch descriptor. No query bank at inference."""
from .radial import io,torch,np,normalize,extract,signed_root
from . import role_secant as se,role_origin as origin,radial

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    c=origin.isolated();d=normalize(signed_root(c[ij[0]]*c[ij[1]])*scale,dim=0).float()
    bank=torch.empty((17100,len(scale)),dtype=torch.float32,device='cuda')
    for l,_,z,ph in extract('photo',ij,scale,'R'):bank[l:l+len(z)]=z
    assert l+len(z)==len(bank);u=(bank@d).double().cpu();A=[];B=[];err=[]
    for l,_,q,sk in extract('sketch',ij,scale,'R'):
        new=normalize(q-(q@d)[:,None]*d,dim=1)
        err.append((new@d).abs().max().item())
        A.append((q@bank.T).cpu());B.append((new@bank.T).cpu())
    a=torch.cat(A);b=torch.cat(B);assert len(a)==14179 and max(err)<1e-5
    del bank,A,B
    rows=[se.assess(a,'original'),se.assess(b,'projection')]
    _,g,s=io.labels();y=g[s].long();n=torch.bincount(s)[s].double()
    ref=torch.zeros(25,len(g),dtype=torch.double)
    for i in range(0,len(y),128):
        sl=slice(i,i+128);ref.index_add_(0,y[sl],a[sl].double()/n[sl,None]/100)
    ref=(ref.sum(0)-ref)/24
    def center(z):return normalize(z-z.mean(-1,keepdim=True),dim=-1)
    corr=(center(ref)*center(u)).sum(1)
    diag=a-ref.float()[y];assert diag.abs().max()<=1
    rows.append(se.assess(diag,'diagnostic'))
    np.savez_compressed(io.OUT/'role_radialaxis.npz',a=np.stack(rows),corr=corr.numpy(),err=max(err),code=io.sha(__file__),sec=io.sha(se.__file__),origin=io.sha(origin.__file__),rad=io.sha(radial.__file__),gpu=torch.cuda.get_device_name(),sk=sk,ph=ph)
if __name__=='__main__':run()
