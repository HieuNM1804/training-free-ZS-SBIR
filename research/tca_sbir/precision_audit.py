"""Measure precision and batch effects before accepting token-condensation data."""
import sys,json,torch
from pathlib import Path
P=Path('/kaggle/working/clip-rank');O=P/'tca-independent-sbir'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,CK
from dataset import Images
from condense import encode

@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().eval();del ck
    m.requires_grad_(False)
    classes=json.loads((P/'sketchy/classes.json').read_text())['sketchy_1']
    paths,_,_=load('sketch',classes);dataset=Images(paths)
    batch=torch.stack([dataset[i] for i in range(8)]).cuda()
    records={}
    for precision in ('float16','float32'):
        if precision=='float32':m=m.float()
        x=batch.to(m.visual.conv1.weight.dtype);records[precision]={}
        for mode in ('native','tca','evit','permuted'):
            for rate in ((0.,) if mode=='native' else (.1,.2)):
                together,_=encode(m,x,mode,rate)
                apart=torch.cat([encode(m,v[None],mode,rate)[0] for v in x])
                difference=(together-apart).abs()
                records[precision][str((mode,rate))]={'maximum':difference.max().item(),'mean':difference.mean().item(),'per_image_max':difference.amax(1).tolist()}
    (O/'precision-audit.json').write_text(json.dumps(records,indent=2));print(json.dumps(records),flush=True)

if __name__=='__main__':main()
