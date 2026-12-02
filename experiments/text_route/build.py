"""Build all preregistered text banks without benchmark images or labels."""
from pathlib import Path
import json,sys,time,torch
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'text-route-v1'
sys.path.insert(0,str(B))
from native_clip import build_model
from caption_encoder import CaptionEncoder,digest
from route_reader import RouteReader

@torch.inference_mode()
def main():
    start=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    words=json.loads((B/'words.json').read_text())
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    expected=json.loads((B/'config.json').read_text())['clip_parameter_sha256'];assert digest(model)==expected
    encoder=CaptionEncoder(model);reader=RouteReader(model)
    prefix=encoder.tokenizer.encode('a sketch of a');start_noun=1+len(prefix)
    sequences=encoder.tokens(['a sketch of a '+w+'.' for w in words]).cuda()
    assert torch.equal(sequences[:,1:start_noun],torch.tensor(prefix,device='cuda')[None].expand(len(words),-1))
    ends=sequences.argmax(-1)
    endings=[encoder.tokenizer.decoder[int(sequences[i,e-1])].replace('</w>','') for i,e in enumerate(ends)]
    assert all(token in ['.',').'] for token in endings),endings
    banks={};errors={};masses={}
    for ids in sequences.split(128):
        outputs,checks,attention=reader(ids,start_noun)
        for key,value in outputs.items():banks.setdefault(key,[]).append(value.cpu())
        for key,value in checks.items():errors[key]=max(errors.get(key,0.),value)
        for key,value in attention.items():masses.setdefault(key,[]).append(value)
    reader.close();assert digest(model)==expected
    banks={k:torch.cat(v) for k,v in banks.items()}
    source=torch.load(B/'raw-text-bank.pt',weights_only=True)['source']
    errors['public_bank']=float((source-banks['native']).abs().max());assert errors['public_bank']==0
    torch.save(dict(banks=banks,masses={k:torch.cat(v) for k,v in masses.items()}),O/'banks.pt')
    report=dict(words=601,parameter_sha256=expected,errors=errors,prefix_length=start_noun,merged_punctuation_count=endings.count(').'),mean_attention_mass={k:float(torch.cat(v).mean()) for k,v in masses.items()},seconds=time.time()-start)
    (O/'construction.json').write_text(json.dumps(report,indent=2));print('BUILD_COMPLETE',json.dumps(report),flush=True)

if __name__=='__main__':main()
