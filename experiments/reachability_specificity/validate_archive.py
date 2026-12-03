from pathlib import Path
import hashlib,json,sys,zipfile
import torch
P=Path('/kaggle/working/clip-rank');O=P/'reachability-specificity-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def state(pid):
    p=Path('/proc')/str(pid)/'stat'
    return p.read_text().split(') ',1)[1].split()[0] if p.exists() else 'missing'

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    status=json.loads((O/'pipeline.json').read_text());assert status['phase']=='complete';assert state(status['pid']) in ['Z','missing']
    source=Path(status['source']);reports={};checks={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        r=json.loads((O/(split+'.json')).read_text());reports[split]=r
        for name,h in r['source_sha256'].items():assert sha(source/name)==h
        e=torch.load(O/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
        v=e['values'];truth=e['truth'];labels=e['labels'];winner=v['winner'];errors={}
        assert torch.equal(v['logits'].argmax(-1),winner)
        assert v['bound'].shape==(1024,601) and torch.isfinite(v['bound']).all()
        assert (v['bound']>=v['shared']-2e-5).all() and (v['bound']>=v['margin']-2e-5).all()
        replay={name:{key:torch.zeros(1024,dtype=torch.float64) for key in ['percentile','matched_gain','matched_win','non_target_positive']} for name in ['logits','bound','shared']}
        for i in range(1024):
            target=int(truth[i]);exclude={int(winner[i]),max(0,target)}
            allowed=torch.tensor([j for j in range(601) if j not in exclude])
            distance=(v['logits'][i,allowed]-v['logits'][i,max(0,target)]).abs()
            assert int(allowed[distance.argmin()])==int(e['matched'][i])
            for name,values in replay.items():
                z=v[name][i];a=z[max(0,target)];b=z[allowed];gap=a-z[e['matched'][i]]
                values['percentile'][i]=((a>b).double()+.5*(a==b).double()).mean()
                values['matched_gain'][i]=gap;values['matched_win'][i]=float(gap>0)+.5*float(gap==0)
                values['non_target_positive'][i]=(b>2e-5).double().mean()
        for name,values in replay.items():
            for key,value in values.items():
                errors[name+'_'+key]=float((value-e['observations'][name][key]).abs().max())
                for group,mask in e['groups'].items():
                    cls=labels[mask];selected=value[mask]
                    macro=float(torch.stack([selected[cls==c].mean() for c in cls.unique()]).mean())
                    record=r['result']['rows'][name][key][group]
                    assert len(selected)==record['count']
                    assert abs(float(selected.mean())-record['mean'])<1e-12 and abs(macro-record['class_macro'])<1e-12
        assert max(errors.values())<1e-12,errors
        wrong=e['groups']['native_wrong'];cls=labels[wrong]
        delta=(replay['bound']['percentile']-replay['logits']['percentile'])[wrong]
        macro=float(torch.stack([delta[cls==c].mean() for c in cls.unique()]).mean())
        matched=replay['bound']['matched_gain'][wrong]
        favorable=sum(float(matched[cls==c].mean())>0 for c in cls.unique())
        assert r['result']['gate_passed']==(macro>0 and favorable>len(cls.unique())/2)
        checks[split]=errors;print('VERIFIED',split,json.dumps(errors),flush=True)
    summary=dict(id='reachability-specificity-v1',status='complete',pipeline_pid=status['pid'],process_state=state(status['pid']),
        results=reports,verified=checks,gate_passed=all(r['result']['gate_passed'] for r in reports.values()),
        diagnostic_only=True,deployable=False,full_benchmark=False)
    (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
    files={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
        (p.suffix in ['.json','.py','.log'] or p.name.endswith('-evidence.pt'))}
    archive=O/'evidence.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in files.items():z.writestr(name,data)
        z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
    print('ARCHIVE',json.dumps(dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=len(files))),flush=True)

if __name__=='__main__':main()
