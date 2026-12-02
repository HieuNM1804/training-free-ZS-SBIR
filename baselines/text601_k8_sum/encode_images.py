"""Encode original sketch or RGB images with the baseline's frozen CLIP protocol."""
from pathlib import Path
import argparse,hashlib,json,torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
from native_clip import build_model
from image_data import Images
HERE=Path(__file__).resolve().parent

def digest(model):
    value=hashlib.sha256()
    for parameter in model.parameters():value.update(parameter.detach().cpu().numpy().tobytes())
    return value.hexdigest()

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths-json',required=True,type=Path)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    paths=json.loads(args.paths_json.read_text())
    assert isinstance(paths,list) and paths and all(isinstance(p,str) and Path(p).is_file() for p in paths)
    expected=json.loads((HERE/'config.json').read_text())['clip_parameter_sha256']
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    jit=torch.jit.load(str(args.checkpoint),map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False)
    del jit
    assert digest(model)==expected
    loader=DataLoader(Images(paths),batch_size=128,num_workers=2,pin_memory=True,shuffle=False)
    features=torch.cat([normalize(model.encode_image(x.cuda(non_blocking=True)).float(),dim=1).cpu() for x in loader])
    assert features.shape==(len(paths),512) and torch.isfinite(features).all()
    assert digest(model)==expected and all(p.grad is None and not p.requires_grad for p in model.parameters())
    args.output.parent.mkdir(parents=True,exist_ok=True);torch.save(features,args.output)
    metadata=dict(paths=paths,count=len(paths),checkpoint_parameter_sha256=expected,training=False,
        augmentation=False,gradients=False,features_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())
    args.output.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(dict(count=len(paths),output=str(args.output),checkpoint_parameter_sha256=expected)))

if __name__=='__main__':main()
