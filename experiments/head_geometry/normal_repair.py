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
    c=(bn*n-b)@inverse;assert float(c.square().sum())<d
    def repair(z):
        q=normalize(z.double(),dim=-1);parallel=q-(q@n)[:,None]*n
        a=parallel@inverse;aa=a.square().sum(-1);ac=(a*c).sum(-1);cc=c.square().sum()-d
        radius=(-ac+(ac.square()-aa*cc).sqrt())/aa
        y=radius[:,None]*parallel+bn*n
        u=(y-b)@inverse
        assert float((u.norm(dim=-1)/d**.5-1).abs().max())<1e-9
        assert float((y@n-bn).abs().max())<1e-10
        return normalize(y,dim=-1)
    def stats(v):return dict(mean=float(v.mean()),max=float(v.max()),min=float(v.min()))
    raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    source=normalize(raw['source'].double(),dim=-1);result={}
    for role in ['source','target']:
        real=saved['text'][role]['exact'];r=repair(real)
        result['text_'+role]=dict(cosine_displacement=stats(1-(r*normalize(real,dim=-1)).sum(-1)))
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        q,g,ql,gl,coverage=load_split(split);sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
        q=normalize(q[sample['indices']].double(),dim=-1);r=repair(q)
        s=q@source.T;t=r@source.T;i=s.topk(8).indices;j=t.topk(8).indices
        result[split]=dict(cosine_displacement=stats(1-(q*r).sum(-1)),
            top1_unchanged=float((i[:,0]==j[:,0]).double().mean()),
            top8_set_overlap=float((i[:,:,None]==j[:,None,:]).any(-1).double().mean()),
            posterior_max_change=float(((100*s.gather(1,i)).softmax(-1)-(100*t.gather(1,i)).softmax(-1)).abs().max()))
    report=dict(derivation='Keep the in-hyperplane direction fixed and solve the quadratic for the positive radius satisfying the theoretical LN sphere. This is a feasibility construction, not a nearest-angle theorem or language-semantic inversion.',
        results=result,labels_used=False,training=False,gradients=False,retrieval_rule=False)
    (O/'normal-repair.json').write_text(json.dumps(report,indent=2));print('NORMAL_REPAIR',json.dumps(report))


if __name__=='__main__':main()
