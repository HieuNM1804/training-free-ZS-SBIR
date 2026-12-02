"""Frozen public text PCA; no image features or benchmark labels are accessed."""
from pathlib import Path
import hashlib,json,sys,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'public-text-pca-v1'
sys.path.insert(0,str(B))
from native_clip import build_model
from caption_encoder import CaptionEncoder,digest

@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    here=Path(__file__).parent
    names=json.loads((here/'imagenet_classes.json').read_text())
    provenance=json.loads((here/'class-provenance.json').read_text())
    assert hashlib.sha256((here/'imagenet_classes.json').read_bytes()).hexdigest()==provenance['classes_sha256']
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    encoder=CaptionEncoder(model)
    imagenet=encoder.encode(['a photo of a '+name+'.' for name in names]).cuda()
    words=json.loads((B/'words.json').read_text())
    target=torch.load(B/'raw-text-bank.pt',weights_only=True)['target']
    replay=encoder.encode(['a photo of a '+name+'.' for name in words])
    assert torch.equal(replay,target.cpu())
    axes={};statistics={}
    for name,t in [('imagenet',imagenet),('openimages',target.cuda())]:
        t=normalize(t.double(),dim=-1);mean=t.mean(0)
        _,s,vh=torch.linalg.svd(t-mean,full_matrices=False);basis=vh[:256].T
        error=float((basis.T@basis-torch.eye(256,device='cuda')).abs().max());assert error<1e-12
        projected=normalize(t[:17]@basis,dim=-1);lifted=projected@basis.T
        lift_error=float((projected@projected.T-lifted@lifted.T).abs().max());assert lift_error<1e-12
        axes[name]=basis.cpu()
        statistics[name]=dict(count=len(t),orthogonality_error=error,lift_error=lift_error,retained_variance=float(s[:256].square().sum()/s.square().sum()),singular_values=s.cpu().tolist())
    assert digest(model)==expected
    torch.save(axes,O/'axes.pt')
    report=dict(rank=256,parameter_sha256=expected,target_bank_exact=True,statistics=statistics,provenance=provenance,axes_sha256=hashlib.sha256((O/'axes.pt').read_bytes()).hexdigest())
    (O/'construction.json').write_text(json.dumps(report,indent=2));print('BUILD_COMPLETE',json.dumps(report),flush=True)

if __name__=='__main__':main()
