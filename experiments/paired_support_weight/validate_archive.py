from pathlib import Path
import hashlib,json,os,sys,zipfile
import torch
P=Path('/kaggle/working/clip-rank');O=P/'paired-support-weight-v1';B=P/'baseline-k8-sum-branch/package'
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
    from diagnostics import per_query_metrics
    reports={};checks={}
    for split in ['sketchy_1','sketchy_2']:
        r=json.loads((O/(split+'.json')).read_text());reports[split]=r
        for name,h in r['source_sha256'].items():assert sha(source/name)==h
        rp=Path(r['raw_remote']['path']);assert sha(rp)==r['raw_remote']['sha256']
        raw=torch.load(rp,map_location='cpu',weights_only=True);e=torch.load(O/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
        previous=torch.load(P/'paired-reference-semantics-v1'/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
        _,g,ql,gl,_=load_split(split);ql=ql[previous['indices']];metric=per_query_metrics();errors={}
        name='sketch_support_photo_weight';query=raw[name].cuda();aps=[];prs=[]
        for i in range(len(query)):
            keep=torch.ones(len(g),dtype=torch.bool);keep[e['paired'][i]]=False;keep[e['alternates'][i]]=False
            ap,pr,_,_=metric(query[i:i+1],g[keep],ql[i:i+1],gl[keep],split);aps.append(ap);prs.append(pr)
        errors['mixed_AP']=float((torch.cat(aps).cpu()-e['results'][name]['ap']).abs().max())
        errors['mixed_precision']=float((torch.cat(prs).cpu()-e['results'][name]['precision']).abs().max())
        values={k:v['ap'].double() for k,v in e['results'].items()}
        ss=values['sketch_support_sketch_weight'];sp=values['sketch_support_photo_weight'];ps=values['photo_support_sketch_weight'];pp=values['photo_support_photo_weight']
        effects=dict(support=(ps-ss+pp-sp)/2,weight=(sp-ss+pp-ps)/2,interaction=pp-ps-sp+ss,total=pp-ss)
        errors['factorial']=max(float((v-e['effects'][k]).abs().max()) for k,v in effects.items())
        assert max(errors.values())==0.,errors;checks[split]=errors
        print('VERIFIED',split,json.dumps(errors),flush=True)
    summary=dict(id='paired-support-weight-v1',status='complete',pipeline_pid=status['pid'],process_state=state(status['pid']),
        results=reports,verified=checks,diagnostic_only=True,deployable=False,full_benchmark=False,
        scope='Two fixed Sketchy samples; source-photo and same-class donor excluded; all photo-informed conditions are privileged diagnostics.')
    (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
    files={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
        (p.suffix in ['.json','.py','.log'] or p.name.endswith('-evidence.pt'))}
    archive=O/'evidence.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in files.items():z.writestr(name,data)
        z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
    print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files))),flush=True)

if __name__=='__main__':main()
