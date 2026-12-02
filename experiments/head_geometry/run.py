"""Checkpoint-derived text-head constraints; all numerical work runs on Kaggle."""
from pathlib import Path
import hashlib,json,os,re,sys,time
import torch
from torch.nn.functional import normalize
from tokenizers.models import BPE
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'head-geometry-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from original_data import load_split


def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def summary(v):
    v=v.double().flatten();v=v[torch.isfinite(v)]
    return dict(count=len(v),mean=float(v.mean()),quantiles=torch.quantile(v,v.new_tensor([0,.01,.25,.5,.75,.99,1])).tolist()) if len(v) else dict(count=0)


@torch.inference_mode()
def main():
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    O.mkdir(exist_ok=True)
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    W=model.text_projection.double();gamma=model.ln_final.weight.double();beta=model.ln_final.bias.double();d=len(gamma)
    A=gamma[:,None]*W;A=A-A.mean(0,keepdim=True);b=beta@W
    U,S,Vh=torch.linalg.svd(A);assert d==512 and float(S[-1]/S[0])<1e-12
    n=Vh[-1];n=n*(1 if b@n>=0 else -1);bn=b@n
    inverse=(Vh[:d-1].T/S[:d-1])@U[:,:d-1].T
    algebra_error=float((A@inverse@A-A).abs().max())
    assert algebra_error<1e-7,algebra_error
    def ray(z):
        q=normalize(z.double(),dim=-1);den=q@n;r=bn/den
        recovered=(r[:,None]*q-b)@inverse
        return dict(normal_alignment=summary(den),positive_scale_fraction=float((r>0).double().mean()),
                    ray_scale=summary(r),relative_residual_radius=summary(recovered.norm(dim=-1)/d**.5))
    words=json.loads((B/'words.json').read_text());vocab=json.loads((P/'vocab.json').read_text())
    merges=[tuple(s.split()) for s in (P/'merges.txt').read_text().splitlines()[1:] if s]
    tokenizer=BPE(vocab,merges,end_of_word_suffix='</w>')
    def tokenize(texts):
        result=torch.zeros(len(texts),77,dtype=torch.long)
        for i,s in enumerate(texts):
            parts=re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+",s.lower())
            seq=[49406]+[t.id for part in parts for t in tokenizer.tokenize(part)]+[49407]
            assert len(seq)<=77;result[i,:len(seq)]=torch.tensor(seq)
        return result.cuda()
    captured={}
    def capture(module,args):captured['pre']=args[0].detach()
    handle=model.ln_final.register_forward_pre_hook(capture)
    raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    text_reports={};saved={}
    for role,template in [('source','a sketch of a {}.'),('target','a photo of a {}.')]:
        ids=tokenize([template.format(w) for w in words]);real=[];exact=[];residual=[]
        for batch in ids.split(128):
            native=model.encode_text(batch);h=captured['pre'][torch.arange(len(batch),device='cuda'),batch.argmax(-1)].double()
            u=h-h.mean(-1,keepdim=True);u=u/(u.square().mean(-1,keepdim=True)+model.ln_final.eps).sqrt()
            y=(u*gamma+beta)@W
            real.append(native);exact.append(y);residual.append(u)
        real=torch.cat(real);exact=torch.cat(exact);residual=torch.cat(residual)
        bank_error=float((normalize(real,dim=-1)-raw[role]).abs().max());assert bank_error<1e-6
        plane_error=float((exact@n-bn).abs().max())
        exact_scale=bn/(normalize(exact,dim=-1)@n)
        float_scale=bn/(normalize(real,dim=-1).double()@n)
        double_error=(exact_scale-exact.norm(dim=-1)).abs()/exact.norm(dim=-1)
        float_error=(float_scale-exact.norm(dim=-1)).abs()/exact.norm(dim=-1)
        text_reports[role]=dict(bank_error=bank_error,plane_max_error=plane_error,actual_radius=summary(residual.norm(dim=-1)/d**.5),
            exact_ray=ray(exact),float32_ray=ray(real),exact_scale_relative_error=summary(double_error),float32_scale_relative_error=summary(float_error))
        saved[role]=dict(exact=exact.cpu(),native=real.cpu(),residual=residual.cpu())
    handle.remove();image_reports={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        q,g,ql,gl,coverage=load_split(split);sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
        image_reports[split]=dict(sketch=ray(q[sample['indices']]),photo=ray(g),coverage=coverage)
    assert digest(model)==expected and all(p.grad is None and not p.requires_grad for p in model.parameters())
    report=dict(parameter_sha256=expected,rank_theoretical=d-1,
        spectrum=summary(S[:-1]),smallest_singular=float(S[-1]),condition_active=float(S[0]/S[-2]),
        projection_spectrum=summary(torch.linalg.svdvals(W)),bias_norm=float(b.norm()),bias_normal_component=float(bn),
        relative_bias_normal_component=float(bn/b.norm()),pseudoinverse_identity_error=algebra_error,
        text=text_reports,images=image_reports,diagnostic_only=True,full_benchmark=False,labels_used=False,
        training=False,gradients=False,new_inference_rule=False,seconds=time.time()-start)
    torch.save(dict(A=A.cpu(),bias=b.cpu(),normal=n.cpu(),spectrum=S.cpu(),text=saved),O/'evidence.pt')
    (O/'report.json').write_text(json.dumps(report,indent=2));print('COMPLETE',json.dumps(report),flush=True)


if __name__=='__main__':main()
