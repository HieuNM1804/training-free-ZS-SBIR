from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'head-support-geometry-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from reader import Reader
from summary import summarize
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=json.loads((B/'config.json').read_text());deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())
    rp=P/'concept-roles-v1'/(split+'-evidence.pt');assert sha(rp)==deps['concept_roles'][split]
    roles=torch.load(rp,weights_only=True,map_location='cpu');cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True,map_location='cpu')
    assert roles['paths']==cache['paths'] and sha(B/'raw-text-bank.pt')==cfg['assets']['raw-text-bank.pt']
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    assert digest(model)==cfg['clip_parameter_sha256'];reader=Reader(model);parts={};errors={}
    for i,pixels in enumerate(DataLoader(Images(cache['paths']),batch_size=32,num_workers=2,shuffle=False)):
        values,checks=reader.score(pixels.cuda(),bank['source'],check=i==0)
        assert torch.equal(values['native'].cpu(),cache['native'][32*i:32*i+len(pixels)])
        assert all(torch.isfinite(v).all() for v in values.values())
        for name,v in values.items():parts.setdefault(name,[]).append(v.cpu())
        for name,v in checks.items():errors[name]=max(errors.get(name,0.),v)
    reader.close();assert digest(model)==cfg['clip_parameter_sha256'] and all(p.grad is None for p in model.parameters())
    del model,reader
    values={k:torch.cat(v) for k,v in parts.items()}
    _,g,ql,gl,_=load_split(split);labels=ql[roles['indices']];del g,gl
    result,evidence=summarize(values,roles['truth'],labels)
    evidence.update(values=values,paths=cache['paths'],indices=roles['indices'])
    torch.save(evidence,O/(split+'-evidence.pt'))
    report=dict(id='head-support-geometry-v1',split=split,queries=len(cache['paths']),result=result,
        errors=errors,parameter_sha256=cfg['clip_parameter_sha256'],parameters_unchanged=True,
        role_sha256=sha(rp),source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
        diagnostic_only=True,deployable=False,full_benchmark=False,training=False,gradients=False,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    print('RESULT',split,json.dumps(result),flush=True);print('COMPLETE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
