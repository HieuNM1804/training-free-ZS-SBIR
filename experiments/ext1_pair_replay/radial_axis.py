"""Weight-only axes and post hoc evaluation of the frozen radial readout."""
from pathlib import Path
from . import radial
from .radial import io,torch,np,extract,freeze,signed_root,normalize

def references(ij,scale):
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);layer=reader.blocks[-1];ln=layer.ln_1;att=layer.attn
    op=dict(out=att.out_proj.weight.double(),gain=reader.visual.ln_post.weight.double(),proj=reader.visual.proj.double())
    W=freeze.linear(att.in_proj_weight[1536:].double().T,op)
    b=ln.bias.double()@W;W=ln.weight.double()[:,None]*W;W-=W.mean(0)
    H=(768/767)*(W.T@W);T=torch.outer(b,b)
    M=torch.stack([H+T,torch.eye(512,device='cuda'),H,T])
    return normalize(signed_root(M[:,ij[0],ij[1]])*scale).float()

@torch.inference_mode()
def run():
    io.setup();ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    U=references(ij,scale);n=U.shape[1];_,gl,src=io.labels();y=gl[src]
    q=torch.zeros(25,n,device='cuda',dtype=torch.double)
    for l,_,z,sketch in extract('sketch',ij,scale,'R'):
        q+=torch.nn.functional.one_hot(y[l:l+len(z)],25).cuda().double().T@z.double()
    q/=torch.bincount(y).cuda()[:,None];out=[]
    for l,_,z,photo in extract('photo',ij,scale,'R'):
        out.append((z.double()@torch.cat([q,U.double()]).T).cpu())
    np.savez_compressed(io.OUT/'radial_axis.npz',x=torch.cat(out).numpy(),qu=(q@U.double().T).cpu().numpy(),uu=(U@U.T).cpu().numpy(),g=gl.numpy(),y=y.numpy(),sketch=sketch,photo=photo,base=io.sha(radial.__file__),code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
