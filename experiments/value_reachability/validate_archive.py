from pathlib import Path
import hashlib,json,math,os,sys,zipfile
import torch
from torch.nn.functional import linear
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'value-reachability-v1';B=P/'baseline-k8-sum-branch/package'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def state(pid):
    p=Path('/proc')/str(pid)/'stat'
    return p.read_text().split(') ',1)[1].split()[0] if p.exists() else 'missing'

@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    status=json.loads((O/'pipeline.json').read_text());assert status['phase']=='complete';assert state(status['pid']) in ['Z','missing']
    source=Path(status['source']);sys.path.insert(0,str(B));sys.path.insert(0,str(source));os.environ['SBIR_DATA_ROOT']=str(P)
    from native_clip import build_model
    from image_data import Images
    from base_reader import Reader
    from original_data import load_split
    from diagnostics import per_query_metrics
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    reader=Reader(model);v=model.visual;block=v.transformer.resblocks[-1];a=block.attn
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda');reports={};checks={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        r=json.loads((O/(split+'.json')).read_text());reports[split]=r
        for name,h in r['source_sha256'].items():assert sha(source/name)==h
        rp=Path(r['raw_remote']['path']);assert sha(rp)==r['raw_remote']['sha256']
        raw=torch.load(rp,weights_only=True,map_location='cpu');e=torch.load(O/(split+'-evidence.pt'),weights_only=True,map_location='cpu')
        errors=dict(native_features=0.,bound_double=0.,shared_bound_double=0.,native_affine=0.)
        for batch,pixels in enumerate(DataLoader(Images(e['paths']),batch_size=32,num_workers=2,shuffle=False)):
            lo=32*batch;hi=lo+len(pixels);d,_=reader.extract(pixels.cuda())
            errors['native_features']=max(errors['native_features'],float((d['native'].cpu()-raw['features']['native'][lo:hi]).abs().max()))
            direction=(bank['source'][e['truth'][lo:hi].clamp_min(0)]-bank['source'][e['rival'][lo:hi]]).float()
            direction[~e['groups']['covered'][lo:hi]]=0
            attention=torch.einsum('bhd,bhnd->bhn',d['query'],d['keys']).div(math.sqrt(d['query'].shape[-1])).softmax(-1)
            mass=1-d['self_mass']
            fixed=d['cls']+linear((d['self_mass']*d['self_value']).flatten(1),a.out_proj.weight,a.out_proj.bias)
            pooled=(mass*torch.einsum('bhn,bhnd->bhd',attention,d['values'])).flatten(1)
            hidden=fixed+linear(pooled,a.out_proj.weight,None)
            message=block.mlp(block.ln_2(hidden));z=hidden+message
            sigma=(z.var(-1,unbiased=False,keepdim=True)+v.ln_post.eps).sqrt()
            w=(direction.double()@v.proj.double().T)*v.ln_post.weight.double()/sigma.double()
            w=w-w.mean(-1,keepdim=True)
            constant=((fixed+message).double()*w).sum(-1)+(v.ln_post.bias.double()*(direction.double()@v.proj.double().T)).sum(-1)
            responses=[];width=d['values'].shape[-1]
            for head in range(a.num_heads):
                projected=linear(d['values'][:,head].double(),a.out_proj.weight[:,head*width:(head+1)*width].double(),None)
                responses.append((projected*w[:,None]).sum(-1)*mass[:,head].double())
            responses=torch.stack(responses,1)
            maximum=constant+responses.max(-1).values.sum(-1)
            shared=constant+responses.sum(1).max(-1).values
            native=constant+(attention.double()*responses).sum((1,2))
            stored=e['observations']
            for key,observed,expected in [('bound_double',maximum,stored['bound']),('shared_bound_double',shared,stored['shared_bound']),('native_affine',native,stored['native_margin'])]:
                errors[key]=max(errors[key],float((observed.cpu()-expected[lo:hi].double()).abs().max()))
            uniform=constant+responses.mean(-1).sum(-1)
            assert (maximum>=shared-1e-10).all() and (maximum>=native-1e-10).all() and (maximum>=uniform-1e-10).all()
        assert max(errors.values())<2e-5,errors
        _,gallery,ql,gl,_=load_split(split);labels=ql[e['indices']];metric=per_query_metrics()
        for name in ['native','head_oracle']:
            ap,precision,_,_=metric(raw['queries'][name].cuda(),gallery,labels,gl,split)
            errors[name+'_AP']=float((ap.cpu()-e['results'][name]['ap']).abs().max())
            errors[name+'_precision']=float((precision.cpu()-e['results'][name]['precision']).abs().max())
            assert errors[name+'_AP']==errors[name+'_precision']==0.
        checks[split]=errors;print('VERIFIED',split,json.dumps(errors),flush=True)
        del raw,e,gallery
    reader.close()
    summary=dict(id='value-reachability-v1',status='complete',pipeline_pid=status['pid'],process_state=state(status['pid']),
        results=reports,verified=checks,diagnostic_only=True,deployable=False,full_benchmark=False,
        limits='The affine certificate freezes the native MLP message and final normalization scale and permits arbitrary independent attention distributions. Recomputed nonlinear outputs are separate interventions. Labels select oracle directions; neither labels nor optimized oracle attention are permitted in deployment.')
    (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
    files={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
        (p.suffix in ['.json','.py','.log'] or p.name.endswith('-evidence.pt'))}
    archive=O/'evidence.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in files.items():z.writestr(name,data)
        z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
    print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files))),flush=True)

if __name__=='__main__':main()
