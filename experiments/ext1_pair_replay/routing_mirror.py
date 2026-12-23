from pathlib import Path
from .tied_exact import io,freeze,torch,np,normalize,score

@torch.inference_mode()
def run():
 io.setup();ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
 reader=io.visual.VisualReadouts(ck);layer=reader.blocks[-1];gain=layer.ln_1.weight.double()
 B=io.fixed.filters(reader).double()*gain;B=B-B.mean(1,True)
 V=layer.attn.in_proj_weight.chunk(3)[2].double()*gain
 H=torch.linalg.pinv(B).T;J=(H@V.T).view(12,12,64)
 torch.testing.assert_close(H@B.T,torch.eye(12,dtype=B.dtype,device=B.device))
 e=torch.arange(768,device=B.device).double().sin();e=e-e.mean()
 torch.testing.assert_close(B@(e-(e@B.T)@H),torch.zeros_like(B@e),atol=1e-9,rtol=1e-9)
 data=[];err=0.;out={}
 for role in ['sketch','photo']:
    v,o,op,meta=freeze.cached(role);rows=[];stats=[]
    for l in range(0,len(v),64):
        sl=slice(l,l+64);a=o['attention'][sl].cuda();F=o['visual'][sl].cuda();raw=freeze.pool(v[sl].cuda(),a,op)
        err=max(err,(normalize(raw)-F).abs().max().item())
        L=a.double().log();assert L.isfinite().all();W=a.double()@(L-L.mean(2,True)).mT
        N=freeze.linear(torch.einsum('bhk,khd->bhd',W,J).flatten(1).float(),op)
        stats.append(torch.stack([(F*normalize(N)).sum(1),N.norm(dim=1)/raw.norm(dim=1)],1).cpu())
        rows.append(normalize(raw-N))
    data.append((o['visual'].cuda(),torch.cat(rows)));out[role]=torch.cat(stats).numpy()
 assert err<1e-5
 # Scores use independent image descriptors. Labels/flags below enter metrics only.
 _,gl,src=io.labels();y=gl[src];j=torch.from_numpy(np.load(io.OUT/'cross_distractor.npz')['j']).long()
 hit=torch.zeros((25,len(gl)),dtype=torch.bool);hit[y,j]=True;flag=hit.sum(0)[None,:]-hit.long()>0
 from .one_direction import audit,ranks
 angle=0.;res=[];lab=gl.int().cuda();ix=torch.full((25,800),-1,device='cuda',dtype=torch.int32)
 for k in range(25):
    idx=torch.where(gl==k)[0];ix[k,:len(idx)]=idx.cuda()
 for k,(x,y0) in enumerate(data):
    x0=normalize(x.double());t=normalize(y0.double());z=2*(x0*t).sum(1,True)*x0-t
    torch.testing.assert_close((z*x0).sum(1),(t*x0).sum(1));torch.testing.assert_close(z.norm(dim=1),x0.norm(dim=1))
    data[k]=(x,y0,z.float());angle=max(angle,abs((z.float()*x).sum(1)-(x*y0).sum(1)).max().item())
 for l in range(0,len(y),64):
    sl=slice(l,l+64);k=y[sl];i=src[sl].cuda();g=j[sl].cuda();b=torch.arange(len(i),device='cuda');cols=[]
    for h,(q,p) in enumerate([(0,0),(1,0),(2,0),(0,1),(0,2)]):
        s=data[0][q][sl]@data[1][p].T;r=ranks(s);ids=ix[k.cuda()]
        if h==0:base=r
        parts=audit(base,r,lab,ids,i,True)[:,:4]
        o=r.argsort(1);pos=(lab[o]==k.cuda()[:,None]).double()
        w=pos/pos.sum(1,True)/torch.arange(1,len(gl)+1,device='cuda')
        loss=(1-pos)*w.flip(1).cumsum(1).flip(1)
        cost=(loss*flag[k].cuda().gather(1,o)).sum(1)
        ap=score.evaluate.batched_metrics(s.cpu(),k,gl,0,100)[:,0].cuda()
        assert (loss.sum(1)+ap-1).abs().max()<1e-6
        cols.append(torch.column_stack([parts,ap,cost,r[b,i],r[b,g],s[b,i],s[b,g]]))
    res.append(torch.stack(cols,1).cpu())
    if l%4096==0:print(l,angle,flush=True)
 np.savez_compressed(io.OUT/'routing_mirror.npz',x=torch.cat(res).numpy(),code=io.sha(__file__),gpu=torch.cuda.get_device_name(),angle=angle,err=err,evaluator=io.sha(score.evaluate.__file__))
if __name__=='__main__':run()