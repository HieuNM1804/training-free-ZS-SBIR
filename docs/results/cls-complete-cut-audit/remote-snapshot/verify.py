from pathlib import Path
import hashlib,json,sys,zipfile
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'cls-complete-cut-audit'
sys.path[:0]=[str(P/'residual-evidence-audit'),str(P/'register-mechanism-audit')]
from native_clip import build_model
from dataset import Images

def mask_hook(mode):
    def apply(module,args,kwargs):
        length=args[0].shape[0];mask=torch.zeros(length,length,device=args[0].device,dtype=args[0].dtype)
        rows=torch.arange(1,length,device=mask.device);sources=rows if mode=='self_cut' else torch.zeros_like(rows)
        mask[rows,sources]=-torch.inf
        assert kwargs.get('attn_mask') is None
        kwargs['attn_mask']=mask
        return args,kwargs
    return apply

@torch.inference_mode()
def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    manifest=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    checks={};scores={};masses={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        report=json.loads((O/(split+'.json')).read_text());raw=torch.load(O/(split+'.pt'),weights_only=True)
        errors={}
        for role,path_key in [('sketch','selected_paths'),('photo','photo_paths')]:
            ds=Images(report[path_key][:32]);pixels=torch.stack([ds[i] for i in range(32)]).cuda()
            for mode in ['cls_cut','self_cut']:
                handles=[b.attn.register_forward_pre_hook(mask_hook(mode),with_kwargs=True) for b in model.visual.transformer.resblocks[:11]]
                actual=normalize(model.encode_image(pixels).float(),dim=-1).cpu()
                for handle in handles:handle.remove()
                expected=raw['features'][role+'_'+mode][:32,0]
                error=float((actual-expected).abs().max());assert error<1e-5,(split,role,mode,error)
                errors[role+'_'+mode]=error
        for name,row in report['reports'].items():
            assert abs(float(raw[name+'_ap'].mean()*100)-row['mAP'])<2e-5
            assert abs(float(raw[name+'_precision'].mean()*100)-row['precision'])<2e-5
            assert report['checks'][name]['ap_max_error']<2e-6 and report['checks'][name]['precision_max_error']<2e-6
        assert report['checks']['sketch_terminal_error']==report['checks']['photo_terminal_error']==0
        assert report['parameter_hash_before']==report['parameter_hash_after']=='0a3e740da052f17eecc5516b852a053d5debb58d34b2b3ad95015d836c36bfa0'
        checks[split]={'direct_torch_mask_feature_errors':errors,'direct_mask_samples_per_domain':32,
                       'raw_tensor_sha256':hashlib.sha256((O/(split+'.pt')).read_bytes()).hexdigest(),'original_checks':report['checks']}
        scores[split]={name:row['mAP'] for name,row in report['reports'].items()};masses[split]=report['native_attention_mass']
        compact={k:v for k,v in raw.items() if k!='features'}
        torch.save(compact,O/(split+'-compact.pt'))
    result={'splits':checks,'scores':scores,'native_attention_mass':masses,'source_verified':True,'training':False,'gradients':False}
    (O/'verification.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result),flush=True)
    files=[f for f in O.iterdir() if f.is_file() and f.suffix in ['.py','.json','.log'] or f.is_file() and f.name.endswith('-compact.pt')]
    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (O/'evidence-manifest.json').write_text(json.dumps(hashes,indent=2));files.append(O/'evidence-manifest.json')
    archive=O/'evidence.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(f,f.name)
    raw=archive.read_bytes();print('ARCHIVE',json.dumps({'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}),flush=True)

if __name__=='__main__':main()
