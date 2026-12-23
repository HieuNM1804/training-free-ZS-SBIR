from . import radial as rr,weight_cross as wc
from .radial import io,torch,np,extract,freeze,normalize,signed_root
@torch.inference_mode()
def run():
 io.setup();_,gl,s=io.labels();g=gl.numpy();y=g[s.numpy()];n=len(g)
 ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
 bank=torch.empty((n,len(scale)),device='cuda')
 for l,_,z,photo in extract('photo',ij,scale,'R'):bank[l:l+len(z)]=z
 v,o,op,meta=freeze.cached('sketch');op={k:t.double() for k,t in op.items()}
 x=np.zeros((25,n,3));ap=np.zeros((len(y),3));white=[]
 for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',io.paths()[0]),64,2,True)):
    l=j*64;sl=slice(l,l+len(b));V=v[sl].cuda().double();A=o['attention'][sl].cuda().double()
    Z=freeze.linear((V*A[...,None]).transpose(1,2).flatten(2),op)
    mask=b.cuda().reshape(len(b),7,32,7,32,3).transpose(2,3).reshape(len(b),49,-1).amin(2)==255
    white.append(mask.cpu().numpy());orders=[]
    for z in (Z,Z*(~mask)[...,None]):
        T=rr.radial(z);q=normalize(signed_root(T[:,ij[0],ij[1]])*scale).float()
        score=(q@bank.T).cpu();orders.append(((score+1)*.5).clamp(min=torch.finfo(score.dtype).eps,max=1.).topk(n,1,sorted=True).indices.numpy())
    for k,(a,h) in enumerate(zip(*orders),l):wc.audit(k,a,h,g,y,x,ap)

    if l%4096==0:print(l,flush=True)
 mask=np.concatenate(white);assert len(mask)==len(y)==14179 and n==17100
 assert mask.sum(1).max()<49
 np.savez_compressed(io.OUT/'white_effect.npz',x=x,ap=ap,white=mask,g=g,y=y,code=io.sha(__file__),base=io.sha(rr.__file__),wc=io.sha(wc.__file__),photo=photo,sketch=meta['sha256'],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
