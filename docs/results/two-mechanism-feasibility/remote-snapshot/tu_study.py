"""Transfer the fixed six-arm control to all TU-Berlin evaluation queries."""
from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'two-mechanism-feasibility'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'runtime-recovery')]
import data
from native_clip import build_model
from prompts import OfflineTokenizer
from waffle_prompts import descriptor_sets,sentence
from banks import build_banks,neighbors
from pilot import digest
from full import main as full_evaluate

@torch.inference_mode()
def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    while not (P/'tuberlin/complete.json').exists():time.sleep(3)
    data.CACHE=P/'tuberlin';classes=json.loads((P/'sketchy/classes.json').read_text())['tuberlin']
    _,_,g=data.load('photo',classes);g=g.cuda()
    native={r:torch.load(P/(r+'.pt'),weights_only=True).cuda() for r in ('drawing','photo')}
    words=json.loads((P/'words.json').read_text());descriptors=descriptor_sets(words)['words']
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);banks,context=build_banks(model,OfflineTokenizer(P),words,g,native,descriptors,sentence)
    after=digest(model);assert before==after and all(not p.requires_grad and p.grad is None for p in model.parameters())
    del model;torch.cuda.empty_cache();ids=neighbors(g)
    torch.save(dict(banks={k:{r:v.cpu() for r,v in b.items()} for k,b in banks.items()},neighbors=ids.cpu()),O/'tuberlin-banks.pt')
    report=dict(contexts=context,descriptors=descriptors,parameters_before=before,parameters_after=after,
        gradients=False,training=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/'tuberlin-banks.json').write_text(json.dumps(report,indent=2))
    full_evaluate('tuberlin')
    from verify import main as verify
    verify('tuberlin')

if __name__=='__main__':main()
