"""Photo output normalization diagnostic."""
from pathlib import Path
from .radial import io,torch,np,normalize,metric
from . import role_secant as se,native_ties as nt,refine_measure as rm

def extract(ck,paths,reference):
    reader=io.visual.VisualReadouts(ck);v=reader.visual;last=reader.blocks[-1]
    assert not any(p.requires_grad for p in v.parameters())
    mean,sd=[torch.tensor(t,device='cuda')[:,None,None] for t in (io.CLIP_MEAN,io.CLIP_STD)]
    states=[];mid=[];norm=[];errs=[]
    hook=last.ln_2.register_forward_pre_hook(lambda mod,args:mid.append(args[0][0].clone()))
    for b in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
        x=b.cuda().permute(0,3,1,2).contiguous().float()/255
        z=v.conv1((x-mean)/sd).flatten(2).transpose(1,2)
        z=v.ln_pre(torch.cat((v.class_embedding.expand(len(z),1,-1),z),1)+v.positional_embedding).transpose(0,1)
        for block in reader.blocks[:-1]:z=block(z)
        f=last(z)[0];assert len(mid)==1
        hs=[mid.pop(),f];g=torch.stack([normalize(v.ln_post(t)@v.proj,dim=1) for t in hs]);states.append(g)
        u=torch.stack(hs).double();u-=u.mean(2,keepdim=True);ln=v.ln_post
        std=(u.square().mean(2,keepdim=True)+ln.eps).sqrt()
        y=(ln.weight.double()*u+ln.bias.double()*std)@v.proj.double()
        errs.append((normalize(y,dim=2)-g).abs().max().item());norm.append(y.norm(dim=2))
    hook.remove();X=torch.cat(states,1);n=torch.cat(norm,1)
    assert torch.equal(X[-1],reference.cuda()) and max(errs)<1e-5
    print('RGB exact',len(paths),max(errs),flush=True);return X,n,max(errs)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];X,n,err=extract(ck,io.paths()[1],c['g'])
    q=c['q'].cuda();z=rm.embed(q,T[0],mu,False);out=[]
    for i,j in [(0,0),(0,1),(1,0),(1,1)]:
        G=X[i]*(n[i]/n[j])[:,None].float();tag=str(i)+str(j)
        def scores(A,B):return torch.cat([(b@B.T).cpu() for b in A.split(64)])
        v=scores(q,G);assert v.abs().max()<8
        out.append(se.assess(v/8,tag+' cos'))
        out.append(se.assess(scores(z,rm.embed(G,T[1],mu,False)),tag+' z'))
        if i==j:out.append(se.assess(v,tag+' orig'))
    ratio=n[1]/n[0]
    np.savez_compressed(io.OUT/'role_normwrite.npz',a=np.stack(out),err=err,ratio=np.quantile(ratio.cpu().numpy(),[0,.05,.5,.95,1]),code=io.sha(__file__),rm=io.sha(rm.__file__),sec=io.sha(se.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
