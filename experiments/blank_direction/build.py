"""Encode one fixed white reference with the original frozen CLIP checkpoint."""
from pathlib import Path
import hashlib,json,sys,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'blank-direction-v1';B=P/'baseline-k8-sum-branch/package'
sys.path.insert(0,str(B))
from native_clip import build_model

def digest(model):
    result=hashlib.sha256()
    for parameter in model.parameters():result.update(parameter.detach().cpu().numpy().tobytes())
    return result.hexdigest()

@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256']
    assert digest(model)==expected
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
    blank=normalize(model.encode_image((torch.ones(1,3,224,224,device='cuda')-mean)/std).float(),dim=-1)
    assert digest(model)==expected and all(p.grad is None for p in model.parameters())
    torch.save(blank.cpu(),O/'blank.pt')
    record=dict(reference='constant white RGB image at native 224x224 size',
        checkpoint_parameter_sha256=expected,training=False,gradients=False,
        blank_sha256=hashlib.sha256((O/'blank.pt').read_bytes()).hexdigest())
    (O/'construction.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
if __name__=='__main__':main()
