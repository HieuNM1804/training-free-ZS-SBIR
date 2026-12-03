from pathlib import Path
import hashlib,json,os,sys,zipfile
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'sibling-state-interchange-v1';B=P/'baseline-k8-sum-branch/package'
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
    visual=model.visual;reports={};checks={};source_sets={}
    for split in ['sketchy_1','sketchy_2']:
        r=json.loads((O/(split+'.json')).read_text());reports[split]=r
        for name,h in r['source_sha256'].items():assert sha(source/name)==h
        rp=Path(r['raw_remote']['path']);assert sha(rp)==r['raw_remote']['sha256']
        raw=torch.load(rp,map_location='cpu',weights_only=True);e=torch.load(O/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
        lookup={int(j):i for i,j in enumerate(e['selected'])}
        good=torch.tensor([lookup[int(j)] for j in e['pairs'][:,1]]);bad=torch.tensor([lookup[int(j)] for j in e['pairs'][:,2]])
        assert torch.equal(raw['states'][0][:1,good],raw['states'][0][:1,bad])
        assert len(e['metrics'])==13 and e['truth'].min()>=0
        errors=dict(features=0.,factorial=0.,metric=0.);source_sets[split]=set(e['source_paths'])
        _,gallery,ql,gl,_=load_split(split);metric=per_query_metrics()
        for boundary in range(13):
            snapshot=raw['states'][boundary];outputs={}
            for name in ['good_cls','good_patches']:
                parts=[]
                for lo in range(0,len(bad),16):
                    hi=min(lo+16,len(bad));x=snapshot[:,bad[lo:hi]].clone()
                    if name=='good_cls':x[:1]=snapshot[:1,good[lo:hi]]
                    else:x[1:]=snapshot[1:,good[lo:hi]]
                    x=x.cuda()
                    for block in visual.transformer.resblocks[boundary:]:x=block(x)
                    parts.append(normalize(visual.ln_post(x[0])@visual.proj,dim=-1).cpu())
                outputs[name]=torch.cat(parts)
                errors['features']=max(errors['features'],float((outputs[name]-e['features'][boundary][name]).abs().max()))
                assert errors['features']<1e-5,errors
                query=raw['queries'][boundary][name].cuda();aps=[];prs=[]
                for i in range(len(query)):
                    keep=torch.ones(len(gallery),dtype=torch.bool);keep[e['pairs'][i,0]]=False
                    ap,pr,_,_=metric(query[i:i+1],gallery[keep],e['labels'][i:i+1],gl[keep],split)
                    aps.append(ap);prs.append(pr)
                stored=e['metrics'][boundary][name]
                errors['metric']=max(errors['metric'],float((torch.cat(aps).cpu()-stored['ap']).abs().max()),float((torch.cat(prs).cpu()-stored['precision']).abs().max()))
            for measure in ['ap','margin']:
                f={k:v[measure].double() for k,v in e['metrics'][boundary].items()}
                c=(f['good_cls']-f['bad']+f['good']-f['good_patches'])/2
                p=(f['good_patches']-f['bad']+f['good']-f['good_cls'])/2
                errors['factorial']=max(errors['factorial'],float((c+p-(f['good']-f['bad'])).abs().max()))
            print('BOUNDARY_VERIFIED',split,boundary,flush=True)
        assert errors['metric']==0. and errors['factorial']<1e-12,errors
        checks[split]=errors;print('VERIFIED',split,json.dumps(errors),flush=True)
        del raw,e,gallery
    summary=dict(id='sibling-state-interchange-v1',status='complete',pipeline_pid=status['pid'],process_state=state(status['pid']),
        results=reports,verified=checks,overlapping_source_photos=len(source_sets['sketchy_1']&source_sets['sketchy_2']),
        diagnostic_only=True,deployable=False,full_benchmark=False,
        limits='Correct/wrong sibling selection is privileged. Hybrid states can be off distribution. All13 boundaries are reported without choosing a deployment layer. Final patch-state invariance follows from the architecture and is not a discovery.')
    (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),sharey=True)
    for ax,(split,report) in zip(axes,reports.items()):
        for name in ['bad','good_cls','good_patches','good']:
            ax.plot(range(13),[100*row['conditions'][name]['mAP'] for row in report['results']],marker='o',markersize=3,label=name)
        ax.set_title(split+' | '+str(report['pairs'])+' sibling pairs');ax.set_xlabel('Residual boundary');ax.set_xticks(range(0,13,2));ax.grid(alpha=.2)
    axes[0].set_ylabel('AP (%) | source photo excluded');axes[1].legend(fontsize=8)
    fig.suptitle('Privileged sibling-state diagnostic; no deployable retrieval result',fontsize=10)
    fig.tight_layout();fig.savefig(O/'boundary-curves.png',dpi=160);plt.close(fig)
    files={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
        (p.suffix in ['.json','.py','.log','.png'] or p.name.endswith('-evidence.pt'))}
    archive=O/'evidence.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in files.items():z.writestr(name,data)
        z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
    print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files))),flush=True)

if __name__=='__main__':main()
