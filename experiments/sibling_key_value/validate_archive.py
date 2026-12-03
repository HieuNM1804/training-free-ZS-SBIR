from pathlib import Path
import hashlib,json,os,sys,zipfile,itertools
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'sibling-key-value-v1';B=P/'baseline-k8-sum-branch/package'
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
    from analysis import posterior
    from native_posterior import NativePosterior
    from vector_query import vector_query
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    bank=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
    base=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),bank['source'],100.)
    visual=model.visual;reports={};checks={}
    for split in ['sketchy_1','sketchy_2']:
        r=json.loads((O/(split+'.json')).read_text());reports[split]=r
        for name,h in r['source_sha256'].items():assert sha(source/name)==h
        e=torch.load(O/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
        parent=P/'sibling-state-interchange-v1'
        prev=torch.load(parent/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
        raw=torch.load(parent/(split+'-raw.pt'),map_location='cpu',weights_only=True)
        lookup={int(j):i for i,j in enumerate(prev['selected'])}
        good=torch.tensor([lookup[int(j)] for j in e['pairs'][:,1]]);bad=torch.tensor([lookup[int(j)] for j in e['pairs'][:,2]])
        states=raw['states'][11];errors=dict(features=0.,metrics=0.,factorial=0.)
        _,gallery,_,gl,_=load_split(split);metric=per_query_metrics()
        for name in e['features']:
            outputs=[]
            for lo in range(0,len(bad),16):
                hi=min(lo+16,len(bad));b=states[:,bad[lo:hi]].cuda();g=states[:,good[lo:hi]].cuda()
                if name.isdigit():ki=int(name)&1;vi=(int(name)>>1)&1
                else:ki=int(name=='permuted_keys');vi=int(name=='permuted_values')
                sources=[b,g];block=visual.transformer.resblocks[-1]
                keys=sources[ki][1:];values=sources[vi][1:]
                permutation=torch.randperm(49,generator=torch.Generator().manual_seed(137)).to(b.device)
                if name=='permuted_keys':keys=keys[permutation]
                if name=='permuted_values':values=values[permutation]
                q=block.ln_1(b[:1]);k=block.ln_1(torch.cat([b[:1],keys],0))
                v=block.ln_1(torch.cat([b[:1],values],0))
                message=block.attn(q,k,v,need_weights=False)[0][0]
                cls=b[0]+message;cls=cls+block.mlp(block.ln_2(cls))
                outputs.append(normalize(visual.ln_post(cls)@visual.proj,dim=-1).cpu())
            errors['features']=max(errors['features'],float((torch.cat(outputs)-e['features'][name]).abs().max()))
            query=e['queries'][name].cuda();aps=[];prs=[]
            dense,_,_=posterior(e['features'][name].cuda(),bank['source'])
            rebuilt=vector_query(base,prev['native'][bad].cuda(),dense)
            assert torch.equal(rebuilt,query)
            for i in range(len(query)):
                keep=torch.ones(len(gallery),dtype=torch.bool);keep[e['pairs'][i,0]]=False
                ap,pr,_,_=metric(query[i:i+1],gallery[keep],e['labels'][i:i+1],gl[keep],split);aps.append(ap);prs.append(pr)
            stored=e['results'][name]
            errors['metrics']=max(errors['metrics'],float((torch.cat(aps).cpu()-stored['ap']).abs().max()),float((torch.cat(prs).cpu()-stored['precision']).abs().max()))
        for measure in ['ap','margin']:
            f={int(k):v[measure].double() for k,v in e['results'].items() if k.isdigit()}
            rebuilt={1:torch.zeros_like(f[0]),2:torch.zeros_like(f[0])}
            for order in itertools.permutations([1,2]):
                subset=0
                for bit in order:
                    rebuilt[bit]+=(f[subset|bit]-f[subset])/2;subset|=bit
            rebuilt[3]=f[3]-f[1]-f[2]+f[0]
            for name,bit in [('keys',1),('values',2),('interaction',3)]:
                errors['factorial']=max(errors['factorial'],float((rebuilt[bit]-e['effects'][measure][name]).abs().max()))
        assert errors['features']<1e-5 and errors['metrics']==0. and errors['factorial']<1e-12,errors
        checks[split]=errors;print('VERIFIED',split,json.dumps(errors),flush=True)
        del raw,e,gallery
    summary=dict(id='sibling-key-value-v1',status='complete',pipeline_pid=status['pid'],process_state=state(status['pid']),
        results=reports,verified=checks,diagnostic_only=True,deployable=False,full_benchmark=False,
        limits='Natural same-source sibling donors are privileged. Four patch key/value combinations and two permutation controls are diagnostic only. Cohorts are label-selected; gains do not establish deployable improvement.')
    (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
    files={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
        (p.suffix in ['.json','.py','.log'] or p.name.endswith('-evidence.pt'))}
    archive=O/'evidence.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in files.items():z.writestr(name,data)
        z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
    print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files))),flush=True)

if __name__=='__main__':main()
