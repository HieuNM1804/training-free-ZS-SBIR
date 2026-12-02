"""Construct weight-only spectral maps and verify the preprojection identity."""
from pathlib import Path
import hashlib,json,sys,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'isoclip-concept-bridge-v1'
sys.path.insert(0,str(B))
from native_clip import build_model
from image_data import Images

def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    config=json.loads((B/'config.json').read_text());expected=config['clip_parameter_sha256']
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    assert digest(model)==expected
    vi=model.visual.proj.double();vt=model.text_projection.double()
    psi=vi@vt.T;u,s,vh=torch.linalg.svd(psi,full_matrices=False)
    um=u[:,150:-50];vm=vh.T[:,150:-50]
    image_projector=um@um.T@vi;text_projector=vm@vm.T@vt
    image_map=torch.linalg.pinv(vi)@image_projector
    text_map=torch.linalg.pinv(vt)@text_projector
    operator_error=float((vi@image_map-image_projector).abs().max());assert operator_error<1e-10
    text_operator_error=float((vt@text_map-text_projector).abs().max());assert text_operator_error<1e-10
    # Forward verification uses original diagnostic paths, never labels.
    sample=torch.load(P/'layer-evidence-v1/sketchy_1-sketch.pt',weights_only=True)['paths'][:32]
    pixels=torch.stack([Images(sample)[i] for i in range(len(sample))]).cuda()
    hidden={}
    handle=model.visual.ln_post.register_forward_hook(lambda m,a,out:hidden.update(image=out.detach()))
    raw=model.encode_image(pixels);handle.remove()
    direct=normalize(hidden['image'].double()@image_projector,dim=-1)
    mapped=normalize(raw.double()@image_map,dim=-1)
    real_feature_error=float((direct-mapped).abs().max());assert real_feature_error<2e-6
    raw_bank=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
    source=normalize(raw_bank['source'].double()@text_map,dim=-1)
    assert torch.isfinite(source).all() and source.shape==(601,512)
    assets=dict(image_map=image_map.cpu(),text_map=text_map.cpu(),source=source.cpu(),singular_values=s.cpu())
    torch.save(assets,O/'maps.pt')
    assert digest(model)==expected and all(p.grad is None for p in model.parameters())
    report=dict(parameter_sha256=expected,operator_error=operator_error,text_operator_error=text_operator_error,
        real_preprojection_error=real_feature_error,rank=len(s),retained=um.shape[1],remove_top=150,remove_bottom=50,
        spectral_summary=dict(largest=float(s[0]),band_start=float(s[150]),band_end=float(s[-51]),smallest=float(s[-1])),
        maps_sha256=hashlib.sha256((O/'maps.pt').read_bytes()).hexdigest(),logit_scale=float(model.logit_scale.exp()),
        labels_used=False,gallery_used=False,training=False,gradients=False)
    (O/'construction.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
