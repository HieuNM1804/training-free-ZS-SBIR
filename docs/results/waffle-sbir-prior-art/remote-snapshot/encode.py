"""Offline, inference-only text banks for the low-novelty WaffleCLIP control."""
import json,sys,time,hashlib
from pathlib import Path
import torch
from torch.nn.functional import normalize
from prompts import OfflineTokenizer,descriptor_sets,sentence
P=Path('/kaggle/working/clip-rank');O=P/'waffle-sbir-prior-art'
CK='/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt'

@torch.inference_mode()
def main(role):
    start=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    names=json.loads((P/'words.json').read_text());assert len(names)==601
    descriptions=descriptor_sets(names);tokenize=OfflineTokenizer(P)
    prefix='a drawing of a ' if role=='drawing' else 'a photo of the '
    model=torch.jit.load(CK,map_location='cuda').eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    def parameter_digest():
        digest=hashlib.sha256()
        for name,parameter in model.named_parameters():
            digest.update(name.encode());digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()
    before=parameter_digest()
    def encode(lines):
        rows=[]
        for i in range(0,len(lines),256):
            ids=tokenize(lines[i:i+256]).cuda()
            rows.append(normalize(model.encode_text(ids).float(),dim=1).cpu())
        return torch.cat(rows)
    native=encode([sentence(prefix,n) for n in names])
    reference=torch.load(P/(role+'.pt'),weights_only=True).float()
    native_error=(native-reference).abs().max().item()
    assert native_error<.003,native_error
    descriptors=descriptions['waffle']
    features=encode([sentence(prefix,n,d) for n in names for d in descriptors]).reshape(len(names),len(descriptors),512)
    banks={'native':native,'words':features[:,::2].mean(1),'characters':features[:,1::2].mean(1),'waffle':features.mean(1)}
    # Official default averages similarities; normalization is a separate control.
    banks['waffle_normalized']=normalize(banks['waffle'],dim=1)
    assert not torch.is_grad_enabled()
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert before==parameter_digest()
    O.mkdir(exist_ok=True);dest=O/(role+'.pt');torch.save(banks,dest)
    report={'role':role,'seed':42,'descriptor_count':30,'native_max_error':native_error,'seconds':time.time()-start,'grad_enabled':False,'parameters_frozen':True,'parameter_sha256_before_and_after':before,'novelty':'low; prior-art SBIR adaptation requiring further development','descriptors':descriptions,'bank_sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
    (O/(role+'.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main(sys.argv[1])
