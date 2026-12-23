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
    H=freeze.linear(torch.eye(768,device='cuda'),op).view(12,64,512).double()
    C=(v[sl].cuda().double()@H)*a[...,None].double()
    m0=C.sum(1,keepdim=True);f=m0.sum(2,keepdim=True)
    d=normalize(m0,dim=-1)-normalize(f,dim=-1)
    dm=normalize(m0-C,dim=-1)-normalize(f-C.sum(2,keepdim=True),dim=-1)
    risk=(dm-d).square().sum(3).mean(1)
    em=(normalize(m0[:,0],dim=-1)-normalize(m,dim=-1)).abs().max().item()
    assert em<1e-5
    F=o['visual'][sl].cuda()@P.float().T;r=ranks(F);ids=ix[y]
    dirs=normalize(m,dim=2);ref0=torch.from_numpy(ref[sl]).cuda();h=src[sl].cuda()
    loss=[]
    for k in range(0,49,7):
        sims=(dirs[:,k:k+7]@P.T).reshape(B*7,-1)
        rank=(sims.argsort(dim=1,descending=True,stable=True).argsort(1)+1).int().contiguous()
        rep=lambda t:t.repeat_interleave(7,dim=0)
        c=audit(rep(r),rank,lab,rep(ids),rep(h),True).reshape(B,7,5)
        err=max(err,(c[:,:,0]-ref0[:,49+k:56+k]).abs().max().item(),(c[:,:,1]+c[:,:,3]+ref0[:,147+k:154+k]-1).abs().max().item())
        loss.append(c[:,:,1])
    rows.append(torch.stack([risk,b,o['edge'][sl].cuda(),torch.cat(loss,1)],1).cpu())
    if l%2048==0:print(l,err,em,flush=True)
 np.savez_compressed(io.OUT/'omission.npz',x=torch.cat(rows).numpy().astype('f'),code=io.sha(__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name(),err=err)
if __name__=='__main__':run()