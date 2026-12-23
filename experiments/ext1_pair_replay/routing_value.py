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
 rank=torch.arange(1,len(gl)+1,dtype=torch.float64);metrics=[];cost=[]
 for q,p in [(0,0),(1,0),(0,1),(1,1)]:
    rows=[];parts=[]
    for l in range(0,len(y),64):
        k=y[l:l+64];s=(data[0][q][l:l+64]@data[1][p].T).cpu()
        m=score.evaluate.batched_metrics(s,k,gl,0,100);rows.append(m)
        r=((s+1)*.5).clamp(torch.finfo(s.dtype).eps,1.).topk(len(gl),1).indices
        pos=(gl[r]==k[:,None]).double();w=pos/pos.sum(1,True)/rank
        loss=(1-pos)*w.flip(1).cumsum(1).flip(1)
        assert (loss.sum(1)+m[:,0]-1).abs().max()<1e-6
        parts.append((loss*flag[k].gather(1,r)).sum(1))
    metrics.append(torch.cat(rows));cost.append(torch.cat(parts));print(q,p,metrics[-1].mean(0),cost[-1].mean(),flush=True)
 np.savez_compressed(io.OUT/'routing_value.npz',**out,x=torch.stack(metrics).numpy(),cost=torch.stack(cost).numpy(),code=io.sha(__file__),gpu=torch.cuda.get_device_name(),err=err,evaluator=io.sha(score.evaluate.__file__),rank=torch.linalg.matrix_rank(B).item())
if __name__=='__main__':run()
