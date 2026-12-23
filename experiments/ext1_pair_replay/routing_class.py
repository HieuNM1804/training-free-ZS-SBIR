from pathlib import Path
from .tied_exact import io,freeze,torch,np,normalize,score

@torch.inference_mode()
def features():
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

 return data,err

@torch.inference_mode()
def run():
 data,err=features();directions=[]
 for x,v in data:
    x0=normalize(x.double());t=normalize(v.double());h=t-(x0*t).sum(1,True)*x0
    assert h.norm(dim=1).min()>1e-8
    directions.append((x,v,(t-2*h).float(),normalize(h).float()))
 q,p=directions
 _,gl,src=io.labels();y=gl[src];j=torch.from_numpy(np.load(io.OUT/'cross_distractor.npz')['j']).long()
 res=[];R=torch.arange(1,len(gl)+1,device='cuda',dtype=torch.double)
 for start in range(0,len(y),64):
    sl=slice(start,start+64);i=src[sl].cuda();g=j[sl].cuda();b=torch.arange(len(i),device='cuda')
    pos=gl.cuda()[None,:]==y[sl].cuda()[:,None];P=pos.sum(1);cols=[];values=[]
    for a,c in [(0,0),(1,0),(2,0),(0,1),(0,2)]:
        s=q[a][sl]@p[c].T
        order=((s.cpu()+1.)*.5).clamp(min=torch.finfo(s.dtype).eps,max=1.).topk(len(gl),1,sorted=True).indices.cuda();m=pos.gather(1,order).double();hit=m.cumsum(1)
        ap=hit*m/R/P[:,None];r=(order==i[:,None]).long().argmax(1)
        if not cols:
            w=m/P[:,None]/R
            signed=w*(R-hit)-(1-m)*w.flip(1).cumsum(1).flip(1);weights=signed.scatter(1,order,signed)
            assert weights.sum(1).abs().max()<1e-10
            assert (weights.clamp_min(0).sum(1)+ap.sum(1)-1).abs().max()<1e-10
        source=ap[b,r];win=(P-hit[b,r])/(P-1)
        cols.append(torch.stack([ap.sum(1),source,win,s[b,i],s[b,g]],1));values.append(s)
    marg=[]
    for u in [(values[1]-values[2])/2,(values[3]-values[4])/2,q[3][sl]@p[0].T,q[0][sl]@p[3].T]:
        u=u.double();pos1=(u*pos).sum(1);neg1=(u*~pos).sum(1)
        right=(pos1-u[b,i])/(P-1);bad=neg1/(len(gl)-P)
        high=(u*weights.clamp_min(0)).sum(1);low=(u*(-weights).clamp_min(0)).sum(1)
        marg.append(torch.stack([u[b,i],right,bad,u[b,g],high,low],1))
    res.append(torch.cat([torch.stack(cols,1).flatten(1),torch.stack(marg,1).flatten(1)],1).cpu())
    if start%4096==0:print(start,err,flush=True)
 np.savez_compressed(io.OUT/'routing_class.npz',x=torch.cat(res).numpy(),code=io.sha(__file__),gpu=torch.cuda.get_device_name(),err=err,evaluator=io.sha(score.evaluate.__file__))
if __name__=='__main__':run()
