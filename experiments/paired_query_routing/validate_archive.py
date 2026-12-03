from pathlib import Path
import hashlib,json,math,os,sys,zipfile
import torch
from torch.nn.functional import linear,normalize
P=Path('/kaggle/working/clip-rank');O=P/'paired-query-routing-v1';B=P/'baseline-k8-sum-branch/package'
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
    from original_data import load_split
    from diagnostics import per_query_metrics
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    visual=model.visual;block=visual.transformer.resblocks[-1];a=block.attn
    hp=torch.randperm(12,generator=torch.Generator().manual_seed(137)).cuda()
    vp=torch.randperm(49,generator=torch.Generator().manual_seed(137)).cuda();reports={};checks={}
    for split in ['sketchy_1','sketchy_2']:
        r=json.loads((O/(split+'.json')).read_text());reports[split]=r
        for name,h in r['source_sha256'].items():assert sha(source/name)==h
        rp=Path(r['raw_remote']['path']);assert sha(rp)==r['raw_remote']['sha256']
        raw=torch.load(rp,map_location='cpu',weights_only=True);e=torch.load(O/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
        previous=torch.load(P/'paired-reference-semantics-v1'/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
        ids={int(j):i for i,j in enumerate(raw['photo_ids'])}
        ref=raw['photo_queries'][torch.tensor([ids[int(j)] for j in e['paired']])]
        other=raw['photo_queries'][torch.tensor([ids[int(j)] for j in e['alternates']])]
        errors={name:0. for name in e['features'] if name!='native'}
        for lo in range(0,len(e['labels']),32):
            hi=min(lo+32,len(e['labels']));d={k:v[lo:hi].cuda() for k,v in raw['sketch'].items()}
            rq=ref[lo:hi].cuda();oq=other[lo:hi].cuda()
            variants=dict(reference_query=(rq,d['values']),same_class_query=(oq,d['values']),
                reference_query_permuted_heads=(rq[:,hp],d['values']),reference_query_permuted_values=(rq,d['values'][:,:,vp]))
            for name,(query,values) in variants.items():
                logits=torch.einsum('bhd,bhnd->bhn',query,d['keys'])/math.sqrt(query.shape[-1])
                weights=logits.softmax(-1)
                pooled=torch.einsum('bhn,bhnd->bhd',weights,values)
                pooled=pooled*(1-d['self_mass'])+d['self_value']*d['self_mass']
                h=d['cls']+linear(pooled.flatten(1),a.out_proj.weight,a.out_proj.bias)
                h=h+block.mlp(block.ln_2(h));out=normalize(visual.ln_post(h)@visual.proj,dim=-1)
                errors[name]=max(errors[name],float((out.cpu()-e['features'][name][lo:hi]).abs().max()))
        assert max(errors.values())<3e-6,errors
        _,g,ql,gl,_=load_split(split);ql=ql[previous['indices']]
        query=raw['queries']['reference_query'].cuda();aps=[];prs=[];metric=per_query_metrics()
        for i in range(len(query)):
            keep=torch.ones(len(g),dtype=torch.bool);keep[e['paired'][i]]=False;keep[e['alternates'][i]]=False
            ap,pr,_,_=metric(query[i:i+1],g[keep],ql[i:i+1],gl[keep],split);aps.append(ap);prs.append(pr)
        errors['primary_AP']=float((torch.cat(aps).cpu()-e['results']['reference_query']['ap']).abs().max())
        errors['primary_precision']=float((torch.cat(prs).cpu()-e['results']['reference_query']['precision']).abs().max())
        assert errors['primary_AP']==errors['primary_precision']==0.
        checks[split]=errors;print('VERIFIED',split,json.dumps(errors),flush=True)
        del raw,e,g
    summary=dict(id='paired-query-routing-v1',status='complete',pipeline_pid=status['pid'],process_state=state(status['pid']),
        results=reports,verified=checks,gate_passed=all(r['gate_passed'] for r in reports.values()),
        diagnostic_only=True,deployable=False,full_benchmark=False,
        limitation='Donor Query contains privileged information. This final-layer intervention cannot establish that all earlier sketch memory lacks semantics. No photo values, source identities or labels are permitted in a deployed method.')
    (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
    files={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
        (p.suffix in ['.json','.py','.log'] or p.name.endswith('-evidence.pt'))}
    archive=O/'evidence.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in files.items():z.writestr(name,data)
        z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
    print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files))),flush=True)

if __name__=='__main__':main()
