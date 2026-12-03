from pathlib import Path
import hashlib,json,os,sys,zipfile
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'sibling-patch-components-v1';B=P/'baseline-k8-sum-branch/package'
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
                bm=b[1:].sum(0,keepdim=True)/49;gm=g[1:].sum(0,keepdim=True)/49
                patches={'native':b[1:],'good_mean':b[1:]-bm+gm,'good_deviation':g[1:]-gm+bm,
                    'good_patches':g[1:],'bad_mean_only':bm.expand_as(b[1:]),'good_mean_only':gm.expand_as(g[1:])}[name]
                x=visual.transformer.resblocks[-1](torch.cat([b[:1],patches],0))
                outputs.append(normalize(visual.ln_post(x[0])@visual.proj,dim=-1).cpu())
            errors['features']=max(errors['features'],float((torch.cat(outputs)-e['features'][name]).abs().max()))
            query=e['queries'][name].cuda();aps=[];prs=[]
            for i in range(len(query)):
                keep=torch.ones(len(gallery),dtype=torch.bool);keep[e['pairs'][i,0]]=False
                ap,pr,_,_=metric(query[i:i+1],gallery[keep],e['labels'][i:i+1],gl[keep],split);aps.append(ap);prs.append(pr)
            stored=e['results'][name]
            errors['metrics']=max(errors['metrics'],float((torch.cat(aps).cpu()-stored['ap']).abs().max()),float((torch.cat(prs).cpu()-stored['precision']).abs().max()))
        for measure in ['ap','margin']:
            f={k:v[measure].double() for k,v in e['results'].items()}
            mean=(f['good_mean']-f['native']+f['good_patches']-f['good_deviation'])/2
            deviation=(f['good_deviation']-f['native']+f['good_patches']-f['good_mean'])/2
            errors['factorial']=max(errors['factorial'],float((mean+deviation-(f['good_patches']-f['native'])).abs().max()))
        assert errors['features']<1e-5 and errors['metrics']==0. and errors['factorial']<1e-12,errors
        checks[split]=errors;print('VERIFIED',split,json.dumps(errors),flush=True)
        del raw,e,gallery
    summary=dict(id='sibling-patch-components-v1',status='complete',pipeline_pid=status['pid'],process_state=state(status['pid']),
        results=reports,verified=checks,diagnostic_only=True,deployable=False,full_benchmark=False,
        limits='Individual donor patch mean can contain semantic content. Deviations include content and amplitude, not just layout. Neither transfer is an eligible inference operation. Cohorts are selected using labels and native recognition.')
    (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
    files={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
        (p.suffix in ['.json','.py','.log'] or p.name.endswith('-evidence.pt'))}
    archive=O/'evidence.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in files.items():z.writestr(name,data)
        z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
    print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files))),flush=True)

if __name__=='__main__':main()
