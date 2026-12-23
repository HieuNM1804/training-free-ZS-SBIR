from .one_direction import audit,io,freeze,torch,np,normalize,ranks
@torch.inference_mode()
def run():
 io.setup();v,o,op,meta=freeze.cached('sketch');P=freeze.source('photo')[0]['visual'].cuda().double()
 _,gl,src=io.labels();Y=gl[src];lab=gl.int().cuda();rows=[];N=len(P)
 ix=torch.full((25,800),-1,dtype=torch.int32,device='cuda')
 for k in range(25):
    z=torch.where(gl==k)[0];ix[k,:len(z)]=z.cuda()
 ref=np.load(io.OUT/'single_ray.npz')['x'];err=0.
 for l in range(0,len(v),64):
    sl=slice(l,l+64);a=o['attention'][sl].cuda();b=a.mean(1);B=len(a);y=Y[sl].cuda()
    m=freeze.linear((v[sl].cuda()*a[...,None]).transpose(1,2).flatten(2),op).double()
    idx=b.argsort(dim=1,descending=True,stable=True)
    R=(m/b.double()[...,None]).gather(1,idx[:,:,None].expand_as(m)).cumsum(1)
    dirs=normalize(torch.cat([R,m],1),dim=2);F=o['visual'][sl].cuda()@P.float().T;r=ranks(F);ids=ix[y];batch=[]
    z=torch.arange(B,device='cuda');v0=torch.from_numpy(ref[sl]).cuda();h=src[sl].cuda()
    for k in [0,49]:
        for t in (0,98):
            j=v0[:,k+t:k+t+49].argmax(1)+k
            sims=dirs[z,j]@P.T
            rank=(sims.argsort(dim=1,descending=True,stable=True).argsort(1)+1).int().contiguous()
            c=audit(r,rank,lab,ids,h,True)[:,:4];batch.append(c)
            err=max(err,(c[:,0]+c[:,2]+v0[:,197]-1).abs().max().item(),(c[:,1]+c[:,3]+v0[z,j+98]-1).abs().max().item(),(c[:,0]-v0[z,j]).abs().max().item())
    rows.append(torch.stack(batch,1).cpu())
    if l%2048==0:print(l,err,flush=True)
 np.savez_compressed(io.OUT/'retained_pairs.npz',x=torch.cat(rows).numpy(),code=io.sha(__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name(),err=err)
if __name__=='__main__':run()