from pathlib import Path
import sys,csv,json,unicodedata,hashlib,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'public-text-query'
sys.path[:0]=[str(P/'residual-evidence-audit'),str(P/'runtime-recovery'),str(P/'two-mechanism-feasibility')]
from native_clip import build_model
from prompts import OfflineTokenizer
def digest(model):
    h=hashlib.sha256()
    for param in model.parameters():h.update(param.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(role):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();csvpath=O/'open-images-v7-classes.csv'
    assert hashlib.sha256(csvpath.read_bytes()).hexdigest()=='84a4373a0efb7fd6d93fe19b0e7ceb6c1b855c233d13b9b78a9a33655c9fdce3'
    with csvpath.open(encoding='utf-8-sig',newline='') as stream:
        terms=sorted({unicodedata.normalize('NFKC',r['DisplayName']).strip().casefold() for r in csv.DictReader(stream)})
    excluded=[t for t in terms if not t.isascii() or not t];terms=[t for t in terms if t.isascii() and t]
    words=json.loads((P/'words.json').read_text());lookup={w:i for i,w in enumerate(words)}
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);assert before=='0a3e740da052f17eecc5516b852a053d5debb58d34b2b3ad95015d836c36bfa0';tokenizer=OfflineTokenizer(P)
    prefix='a drawing of a ' if role=='drawing' else 'a photo of the '
    tokens=tokenizer([prefix+t+'.' for t in terms]);features=[]
    for i,x in enumerate(tokens.split(256)):
        features.append(normalize(model.encode_text(x.cuda()).float(),dim=1).cpu())
        if i%20==0:print('ENCODE',role,i,flush=True)
    bank=torch.cat(features);native=torch.load(P/(role+'.pt'),weights_only=True)
    for i,t in enumerate(terms):
        if t in lookup:bank[i]=native[lookup[t]]
    after=digest(model);assert before==after and all(not p.requires_grad and p.grad is None for p in model.parameters())
    torch.save(dict(words=terms,bank=bank),O/(role+'-bank.pt'))
    report=dict(role=role,words=len(terms),excluded=excluded,seconds=time.time()-start,
        parameters_before=before,parameters_after=after,gradients=False,training=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        bank_sha256=hashlib.sha256((O/(role+'-bank.pt')).read_bytes()).hexdigest())
    (O/(role+'-encode.json')).write_text(json.dumps(report,indent=2));print('DONE',role,flush=True)

if __name__=='__main__':main(sys.argv[1])
