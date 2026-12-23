"""Single frozen direction from positional parameters. Labels enter in assessment only."""
from pathlib import Path
from .radial import io, torch as t, np, freeze, radial, normalize, signed_root, extract, metric
from . import role_secant as se
from torch.nn.functional import linear

def axis(ij, scale):
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==io.visual.CHECKPOINT_SHA
    reader=io.visual.VisualReadouts(ck); v=reader.visual; last=reader.blocks[-1]
    z=v.positional_embedding.clone(); z[0]+=v.class_embedding
    z=v.ln_pre(z)[:,None]
    for block in reader.blocks[:-1]: z=block(z)
    z=last.ln_1(z[1:,0]); a=linear(z,io.fixed.filters(reader)).T.softmax(-1)
    h=linear(z,last.attn.in_proj_weight.chunk(3)[2]).reshape(49,12,64)
    op=dict(out=last.attn.out_proj.weight,gain=v.ln_post.weight,proj=v.proj)
    m=freeze.linear((a.T[:,:,None]*h).reshape(49,-1),op)
    u=radial(m[None].double())[0]
    return normalize(signed_root(u[ij[0],ij[1]])*scale,dim=0).float()

@t.inference_mode()
def run():
    io.setup(); t.set_num_threads(3)
    ij=t.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    u=axis(ij,scale); assert abs(u.norm()-1)<1e-6
    bank=t.empty(17100,len(u),device='cuda');ws=[];out=[]
    for i,_,z,ph in extract('photo',ij,scale,'R'): bank[i:i+len(z)]=z
    g=bank@u
    for i,_,q,sk in extract('sketch',ij,scale,'R'):
        ws.append((q@u).cpu());out.append((q@bank.T).cpu())
        if not i:
            h=bank[:32]-g[:32,None]*u
            t.testing.assert_close(q@h.T,(out[-1][:,:32].cuda()-(q@u)[:,None]*g[:32]),atol=1e-5,rtol=1e-4)
            assert (h@u).abs().max()<1e-6
    x=t.cat(out);w=t.cat(ws);g=g.cpu();del out,bank
    _,lab,s=io.labels(); y=lab[s].long();n=s.bincount()[s].double()
    ref=t.zeros(25,len(lab),dtype=t.double)
    for j in range(0,len(y),128):
        sl=slice(j,j+128);ref.index_add_(0,y[sl],x[sl].double()/n[sl,None]/100)
    ref=(ref.sum(0)-ref)/24
    center=lambda a:a-a.mean(-1,keepdim=True)
    corr=(normalize(center(ref))*normalize(center(g.double()),dim=0)).sum(1)
    rows=[];extra=[]
    for tag,score in [('R',x),('projection',x-w[:,None]*g)]:
        assert score.abs().max()<=1
        rows.append(se.assess(score,tag)); vals=[]
        for l in range(0,len(y),64):
            sl=slice(l,l+64);q=score[sl]
            m=metric.evaluate.batched_metrics(q,y[sl],lab,200,200)
            ref1=metric.metrics.evaluate_batch([(q[-1],y[sl][-1])],lab,200,200)
            assert (m[-1]-ref1[0]).abs().max()<1e-6
            vals.append(m.double())
        extra.append(t.zeros(25,2,dtype=t.double).index_add_(0,y,t.cat(vals)).numpy())
    np.savez_compressed(io.OUT/'role_posnull.npz',a=rows,extra=extra,corr=corr.numpy(),q=[w.min().item(),w.mean().item(),w.max().item()],g=[g.min().item(),g.mean().item(),g.max().item()],gpu=t.cuda.get_device_name(),sk=sk,ph=ph,code=io.sha(__file__),sec=io.sha(se.__file__),ck=io.visual.CHECKPOINT_SHA,ev=io.sha(metric.evaluate.__file__))
if __name__=='__main__':run()
