"""Additional fixed descriptor seeds for a low-novelty prior-art robustness audit."""
import json,sys,time,hashlib
from pathlib import Path
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'waffle-seed-robustness'
sys.path.insert(0,str(P/'waffle-sbir-prior-art'))
from prompts import OfflineTokenizer,descriptor_sets,sentence
CK='/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt'

@torch.inference_mode()
def main(role):
    start=time.time();torch.set_num_threads(1)
    names=json.loads((P/'words.json').read_text());tokenize=OfflineTokenizer(P)
    model=torch.jit.load(CK,map_location='cuda').eval()
    for p in model.parameters():p.requires_grad_(False)
    def digest():
        h=hashlib.sha256()
        for name,p in model.named_parameters():h.update(name.encode());h.update(p.cpu().numpy().tobytes())
        return h.hexdigest()
    before=digest();prefix='a drawing of a ' if role=='drawing' else 'a photo of the '
    banks={};descriptors={}
    for seed in (7,19,73,101):
        words=descriptor_sets(names,seed=seed,count=15)['words'];descriptors[str(seed)]=words
        lines=[sentence(prefix,name,word) for name in names for word in words]
        pieces=[]
        for i in range(0,len(lines),256):pieces.append(normalize(model.encode_text(tokenize(lines[i:i+256]).cuda()).float(),dim=1).cpu())
        banks[str(seed)]=torch.cat(pieces).reshape(len(names),15,512).mean(1)
        print(role,seed,'complete',flush=True)
    assert before==digest() and not torch.is_grad_enabled()
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    O.mkdir(exist_ok=True);f=O/(role+'.pt');torch.save(banks,f)
    report={'role':role,'seeds':[7,19,73,101],'descriptors':descriptors,'parameter_sha256':before,'bank_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'no_gradients_or_training':True,'seconds':time.time()-start,'novelty':'low; fixed-seed robustness audit of prior art'}
    (O/(role+'.json')).write_text(json.dumps(report,indent=2))

if __name__=='__main__':main(sys.argv[1])
