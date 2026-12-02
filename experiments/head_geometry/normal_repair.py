"""Construct a text-head-feasible direction without data fitting or a cutoff."""
from pathlib import Path
import json,os,sys,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'head-geometry-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split


@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    saved=torch.load(O/'evidence.pt',weights_only=True,map_location='cuda')
    A,b,n=saved['A'],saved['bias'],saved['normal'];U,S,Vh=torch.linalg.svd(A)
    inverse=(Vh[:-1].T/S[:-1])@U[:,:-1].T;bn=b@n;d=A.shape[0]
    c=(bn*n-b)@inverse
    def repair(z):
        q=normalize(z.double(),dim=-1);parallel=q-(q@n)[:,None]*n
        a=parallel@inverse;aa=a.square().sum(-1);ac=(a*c).sum(-1);cc=c.square().sum()-d
        discriminant=ac.square()-aa*cc
        radii=torch.stack([(-ac-discriminant.clamp_min(0).sqrt())/aa,(-ac+discriminant.clamp_min(0).sqrt())/aa],-1)
        valid=(discriminant[:,None]>=0)&(radii>0)
        candidates=radii[:,:,None]*parallel[:,None]+bn*n
        directions=normalize(candidates,dim=-1)
        alignment=(directions*q[:,None]).sum(-1).masked_fill(~valid,-torch.inf)
        index=alignment.argmax(-1);rows=torch.arange(len(q),device=q.device)
        y=candidates[rows,index];feasible=valid.any(-1)
        u=(y[feasible]-b)@inverse
        if feasible.any():
            assert float((u.norm(dim=-1)/d**.5-1).abs().max())<1e-9
            assert float((y[feasible]@n-bn).abs().max())<1e-10
        return normalize(y,dim=-1),feasible,valid.sum(-1)
    def stats(v):return dict(count=v.numel(),mean=float(v.mean()),max=float(v.max()),min=float(v.min())) if v.numel() else dict(count=0)
    raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    source=normalize(raw['source'].double(),dim=-1);result={}
    for role in ['source','target']:
        real=saved['text'][role]['exact'];r,valid,roots=repair(real)
        result['text_'+role]=dict(feasible_fraction=float(valid.double().mean()),two_positive_roots=float((roots==2).double().mean()),cosine_displacement=stats((1-(r*normalize(real,dim=-1)).sum(-1))[valid]))
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        q,g,ql,gl,coverage=load_split(split);sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
        q=normalize(q[sample['indices']].double(),dim=-1);r,valid,roots=repair(q)
        s=q@source.T;t=r@source.T;i=s.topk(8).indices;j=t.topk(8).indices
        result[split]=dict(feasible_fraction=float(valid.double().mean()),two_positive_roots=float((roots==2).double().mean()),cosine_displacement=stats((1-(q*r).sum(-1))[valid]),
            top1_unchanged=float((i[valid,0]==j[valid,0]).double().mean()) if valid.any() else None,
            top8_set_overlap=float((i[valid,:,None]==j[valid,None,:]).any(-1).double().mean()) if valid.any() else None,
            posterior_max_change=float(((100*s.gather(1,i)).softmax(-1)-(100*t.gather(1,i)).softmax(-1))[valid].abs().max()) if valid.any() else None)
    report=dict(derivation='Keep the in-hyperplane direction fixed and solve the quadratic for all positive radii satisfying the theoretical LN sphere; choose the closest angular direction if feasible. Report directions without an intersection. This is a feasibility construction, not a nearest-angle theorem or language-semantic inversion.',
        affine_origin_squared_radius=float(c.square().sum()),ln_squared_radius=d,
        correction='The initial diagnostic incorrectly assumed the affine-plane origin lay inside the ellipsoid. That assertion failed; both roots and no-intersection cases are now handled and the failed run is retained.',
        results=result,labels_used=False,training=False,gradients=False,retrieval_rule=False)
    (O/'normal-repair.json').write_text(json.dumps(report,indent=2));print('NORMAL_REPAIR',json.dumps(report))


if __name__=='__main__':main()
