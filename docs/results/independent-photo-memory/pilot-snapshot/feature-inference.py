from pathlib import Path
import hashlib,os,sys
os.environ['XFORMERS_DISABLED']='1'
import numpy as np
import torch
from PIL import Image
P=Path('/kaggle/working/clip-rank/independent-encoder-diagnosis')
sys.path.insert(0,str(P/'source'))
from dinov2.hub.backbones import dinov2_vits14

class Images(torch.utils.data.Dataset):
    def __init__(self,paths):self.paths=paths
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):
        with Image.open(self.paths[i]) as im:
            array=np.array(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR),copy=True)
        x=torch.from_numpy(array).permute(2,0,1).float()/255
        return (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]

def fingerprint(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def load_model():
    checkpoint=P/'dinov2_vits14_pretrain.pth'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
    model=dinov2_vits14(pretrained=False)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    return model.float().cuda().eval().requires_grad_(False)

@torch.inference_mode()
def encode(model,paths):
    outputs=[]
    loader=torch.utils.data.DataLoader(Images(paths),batch_size=128,shuffle=False,num_workers=4,pin_memory=True)
    for batch in loader:
        result=torch.nn.functional.normalize(model(batch.cuda(non_blocking=True)),dim=1)
        outputs.append(result.cpu())
    out=torch.cat(outputs);assert torch.isfinite(out).all()
    fixture=torch.stack([Images(paths)[i] for i in range(4)]).cuda()
    repeated=torch.nn.functional.normalize(model(fixture),dim=1).cpu()
    error=float((repeated-out[:4]).abs().max());assert error<2e-5,error
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    return out,dict(batch_feature_error=error,gradients_absent=True)