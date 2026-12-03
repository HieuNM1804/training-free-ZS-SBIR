"""Independent query replay and paired-photo exclusion checks on Kaggle."""
from pathlib import Path
import hashlib,json,os,re,sys,zipfile
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'paired-reference-semantics-v1';B=P/'baseline-k8-sum-branch/package'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def state(pid):
    p=Path('/proc')/str(pid)/'stat'
    return p.read_text().split(') ',1)[1].split()[0] if p.exists() else 'missing'

@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    status=json.loads((O/'pipeline.json').read_text());assert status['phase']=='complete';assert state(status['pid']) in ['Z','missing']
    source=Path(status['source']);sys.path.insert(0,str(B));sys.path.insert(0,str(source));os.environ['SBIR_DATA_ROOT']=str(P)
    from original_data import load_split
    from native_posterior import NativePosterior
    from vector_query import vector_query
    from diagnostics import per_query_metrics
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    base=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
    reports={};checks={};seen={}
    for split in ['sketchy_1','sketchy_2']:
        r=json.loads((O/(split+'.json')).read_text());reports[split]=r
        for name,h in r['source_sha256'].items():assert sha(source/name)==h,name
        rawpath=Path(r['raw_remote']['path']);assert sha(rawpath)==r['raw_remote']['sha256']
        raw=torch.load(rawpath,weights_only=True,map_location='cpu');e=torch.load(O/(split+'-evidence.pt'),weights_only=True,map_location='cpu')
        cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True,map_location='cpu')
        q=cache['native'].cuda();_,g,ql,gl,_=load_split(split);ql=ql[e['indices']];assert torch.equal(ql,e['labels'])
        paired=e['paired'];alternate=e['alternates'];assert (paired!=alternate).all()
        for i,path in enumerate(e['paths']):
            a=Path(path);b=Path(e['photo_paths'][paired[i]]);assert a.parent.name==b.parent.name and re.sub(r'-[0-9]+$','',a.stem)==b.stem
            assert gl[paired[i]]==ql[i] and gl[alternate[i]]==ql[i]
        errors={'native_query':float((base(q).cpu()-raw['queries']['native']).abs().max())}
        for name in e['selection']:
            features=q if name=='native_dense_replay' else g[alternate if name=='same_class_other_target' else paired]
            text=bank['source' if name in ['native_dense_replay','reference_source'] else 'target'].double()
            values,ids=(normalize(features.double(),dim=-1)@text.T).topk(8,-1);weights=(100*values).softmax(-1)
            assert torch.equal(ids.cpu(),e['selection'][name]['ids']) and torch.equal(weights.cpu(),e['selection'][name]['weights'])
            dense=torch.zeros(len(q),601,device='cuda',dtype=torch.float64).scatter_(1,ids,weights)
            errors[name+'_query']=float((vector_query(base,q,dense).cpu()-raw['queries'][name]).abs().max())
        metric=per_query_metrics();ap,pr,_,_=metric(raw['queries']['native'].cuda(),g,ql,gl,split)
        errors['native_full_AP']=float((ap.cpu()-e['results']['official_full_gallery']['native']['ap']).abs().max())
        apos=[];ppos=[];all_indices=torch.arange(len(g));query=raw['queries']['reference_target'].cuda()
        for i in range(len(q)):
            keep=torch.ones(len(g),dtype=torch.bool);keep[paired[i]]=False;keep[alternate[i]]=False
            assert int(keep.sum())==len(g)-2
            a,b,_,_=metric(query[i:i+1],g[keep],ql[i:i+1],gl[keep],split);apos.append(a);ppos.append(b)
        ref=e['results']['diagnostic_two_oracle_photos_removed']['reference_target']
        errors['oracle_excluded_AP']=float((torch.cat(apos).cpu()-ref['ap']).abs().max())
        errors['oracle_excluded_precision']=float((torch.cat(ppos).cpu()-ref['precision']).abs().max())
        assert max(errors.values())==0.,errors
        checks[split]=errors;seen[split]=dict(queries=set(e['paths']),photos={e['photo_paths'][j] for j in paired.tolist()})
        print('VERIFIED',split,json.dumps(errors),flush=True)
    overlap={name:len(seen['sketchy_1'][name]&seen['sketchy_2'][name]) for name in ['queries','photos']}
    summary=dict(id='paired-reference-semantics-v1',status='complete',pipeline_pid=status['pid'],process_state=state(status['pid']),
        verified=checks,sample_overlap=overlap,results=reports,diagnostic_only=True,deployable=False,full_benchmark=False,
        limitation='Both photo transfer and same-class donor are privileged diagnostics. No achievable gain or new method is inferred from oracle performance.')
    (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
    members={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
        (p.suffix in ['.py','.json','.log'] or p.name.endswith('-evidence.pt'))}
    archive=O/'evidence.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in members.items():z.writestr(name,data)
        z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in members.items()}))
    print('ARCHIVE',json.dumps(dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),members=len(members))),flush=True)


if __name__=='__main__':main()
