"""Replay saved query construction, label summaries and exact factorial algebra on Kaggle."""
from pathlib import Path
import hashlib,json,os,sys,zipfile
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'mlp-route-factorial-v1';B=P/'baseline-k8-sum-branch/package'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def state(pid):
    p=Path('/proc')/str(pid)/'stat'
    return p.read_text().split(') ')[1].split()[0] if p.exists() else 'missing'


@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    pipeline=json.loads((O/'pipeline.json').read_text());assert pipeline['phase']=='complete';assert state(pipeline['pid']) in ['Z','missing']
    source=Path(pipeline['source']);sys.path.insert(0,str(B));sys.path.insert(0,str(source));os.environ['SBIR_DATA_ROOT']=str(P)
    from native_posterior import NativePosterior
    from original_data import load_split
    from diagnostics import per_query_metrics
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda');bridge=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
    summaries={};verified={};table={};raws={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        r=json.loads((O/(split+'.json')).read_text());summaries[split]=r
        for name,h in r['source_sha256'].items():assert sha(source/name)==h,name
        path=Path(r['raw_remote']['path']);assert sha(path)==r['raw_remote']['sha256'];raw=torch.load(path,weights_only=True,map_location='cpu')
        e=torch.load(O/(split+'-evidence.pt'),weights_only=True,map_location='cpu');errors=dict(query=0.,recognition=0.,factorial=0.,metrics=0.,scores=0.)
        _,gallery,ql,gl,_=load_split(split);ql=ql[e['indices']]
        live_ap,live_precision,_,_=per_query_metrics()(bridge(raw['domains']['sketch']['features']['native'].cuda()),gallery,ql,gl,split)
        errors['native_per_query_AP']=float((live_ap.cpu()-e['results']['native']['ap']).abs().max())
        errors['native_per_query_precision']=float((live_precision.cpu()-e['results']['native']['precision']).abs().max())
        del gallery
        for name,features in raw['domains']['sketch']['features'].items():
            errors['query']=max(errors['query'],float((bridge(features.cuda()).cpu()-raw['outputs'][name]).abs().max()))
        for domain,d in raw['domains'].items():
            labels=e['domain_labels'][domain];truth=e['truth'][domain];covered=truth>=0;native_correct=e['predictions'][domain]['native'][:,0]==truth
            text=bank['source' if domain=='sketch' else 'target'].double()
            for name,features in d['features'].items():
                matrix=(normalize(features.double().cuda(),dim=-1)@text.T).cpu();errors['scores']=max(errors['scores'],float((matrix-d['scores'][name]).abs().max()))
                ids=matrix.topk(8,-1).indices;assert torch.equal(ids,e['predictions'][domain][name]);correct=ids[:,0]==truth
                row=r['recognition'][domain][name]
                assert int((covered&correct&~native_correct).sum())==row['corrected'] and int((covered&~correct&native_correct).sum())==row['broken']
                errors['recognition']=max(errors['recognition'],abs(float(correct[covered].double().mean())-row['top1']))
            v=e['margins'][domain];ix=v['indices'];t=v['truth'];rival=v['rival'];scores0=d['scores']['native'][ix].clone();scores0[torch.arange(len(ix)),t]=-torch.inf
            assert torch.equal(scores0.argmax(-1),rival)
            for name,margin in v['margins'].items():assert torch.equal(margin,d['scores'][name][ix,t]-d['scores'][name][ix,rival])
        for group,values,stored in [('AP',{k:v['ap'].double() for k,v in e['results'].items()},e['ap_effects'])]+[
                (domain,v['margins'],v['effects']) for domain,v in e['margins'].items()]:
            n=values['native'].double();q=values['remove_mlp_from_qk'].double();v=values['remove_mlp_from_v'].double();b=values['remove_mlp_from_qkv'].double()
            effects=dict(qk=(n-q+v-b)/2,value=(n-v+q-b)/2,interaction=n-q-v+b,total=n-b)
            for name,value in effects.items():errors['factorial']=max(errors['factorial'],float((value-stored[name]).abs().max()))
            errors['factorial']=max(errors['factorial'],float((effects['qk']+effects['value']-effects['total']).abs().max()))
        table[split]={}
        for row in r['results']:
            name=row['condition'];ap=e['results'][name]['ap'];precision=e['results'][name]['precision'];delta=ap-e['results']['native']['ap']
            for value,reported in [(float(ap.mean()),row['mAP']),(float(precision.mean()),row['precision']),(float(delta.mean()),row['delta_native'])]:
                errors['metrics']=max(errors['metrics'],abs(value-reported))
            macro=float(torch.stack([delta.double()[e['labels']==c].mean() for c in e['labels'].unique()]).mean())
            errors['metrics']=max(errors['metrics'],abs(macro-row['class_macro_delta']))
            table[split][name]={k:row[k] for k in ['mAP','precision','delta_native','class_macro_delta','top1_covered','corrected','broken']}
        assert max(errors.values())<1e-12,errors
        primary=table[split]['remove_mlp_from_qk'];gate=(primary['delta_native']>0 and primary['class_macro_delta']>0 and primary['corrected']>primary['broken'] and table[split]['remove_mlp_from_qk_rms']['delta_native']>0 and table[split]['remove_mlp_from_v']['delta_native']<=0)
        assert gate==r['gate_passed'];verified[split]=errors;raws[split]=r['raw_remote'];print('VERIFIED',split,json.dumps(errors),flush=True)
        del raw,e
    summary=dict(id='mlp-route-factorial-v1',phase='complete',pid=pipeline['pid'],process_state=state(pipeline['pid']),
        gate_passed=all(r['gate_passed'] for r in summaries.values()),split_gates={s:r['gate_passed'] for s,r in summaries.items()},table=table,
        verified=verified,raw_remote=raws,errors={s:r['errors'] for s,r in summaries.items()},
        recognition={s:r['recognition'] for s,r in summaries.items()},mechanism={s:r['mechanism'] for s,r in summaries.items()},
        full_benchmark=False,diagnostic_only=True,queries_per_split=1024,training=False,gradients=False,augmentation=False,ensemble=False,
        limitations='Finite zero-message interventions may leave training distribution. Frozen-scale path convention is explicit; refreshed-LN and RMS controls are included. No full-query benchmark or new discovery claimed by the factorial alone.')
    (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
    members={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
        (p.suffix in ['.py','.json','.log'] or p.name.endswith('-evidence.pt'))}
    archive=O/'evidence.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for n,b in members.items():z.writestr(n,b)
        z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in members.items()}))
    print('TABLE',json.dumps(table),flush=True)
    print('ARCHIVE',json.dumps(dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),members=len(members))),flush=True)


if __name__=='__main__':main()
