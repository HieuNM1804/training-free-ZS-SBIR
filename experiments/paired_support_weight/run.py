from pathlib import Path
import hashlib,json,os,sys,time
import torch
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'paired-support-weight-v1';PRE=P/'paired-reference-semantics-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_posterior import NativePosterior
from original_data import load_split
from diagnostics import per_query_metrics
from analysis import grouped
from queries import construct
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())[split]
    for suffix,h in deps.items():assert sha(PRE/(split+suffix))==h,suffix
    e=torch.load(PRE/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
    prior=torch.load(PRE/(split+'-raw.pt'),map_location='cpu',weights_only=True)['queries']
    cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),map_location='cpu',weights_only=True)
    assert e['paths']==cache['paths'];q=cache['native'].cuda()
    _,g,ql,gl,coverage=load_split(split);ql=ql[e['indices']];assert torch.equal(ql,e['labels'])
    bank=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
    base=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),bank['source'],100.)
    queries,selection,observations=construct(q,g[e['paired']],bank,base)
    errors={}
    for name,old in [('sketch_support_sketch_weight','native_dense_replay'),('photo_support_photo_weight','reference_target')]:
        errors[name]=float((queries[name].cpu()-prior[old]).abs().max());assert errors[name]==0.,errors
    results={};rows={};metric=per_query_metrics()
    for name,query in queries.items():
        aps=[];prs=[]
        for i in range(len(q)):
            keep=torch.ones(len(g),dtype=torch.bool);keep[e['paired'][i]]=False;keep[e['alternates'][i]]=False
            ap,pr,mk,pk=metric(query[i:i+1],g[keep],ql[i:i+1],gl[keep],split);aps.append(ap);prs.append(pr)
        ap=torch.cat(aps).cpu();precision=torch.cat(prs).cpu();results[name]=dict(ap=ap,precision=precision)
        if name in ['sketch_support_sketch_weight','photo_support_photo_weight']:
            old='native_dense_replay' if name.startswith('sketch') else 'reference_target'
            reference=e['results']['diagnostic_two_oracle_photos_removed'][old]
            assert torch.equal(ap,reference['ap']) and torch.equal(precision,reference['precision'])
        delta=ap-results['sketch_support_sketch_weight']['ap']
        rows[name]=dict(mAP=float(ap.mean()),precision=float(precision.mean()),map_k=mk,p_k=pk,
            delta={group:grouped(delta,ql,e['paired'],mask) for group,mask in e['groups'].items()})
        print('RESULT',split,name,float(ap.mean()),float(delta.mean()),flush=True)
    f={k:v['ap'].double() for k,v in results.items()}
    ss=f['sketch_support_sketch_weight'];sp=f['sketch_support_photo_weight']
    ps=f['photo_support_sketch_weight'];pp=f['photo_support_photo_weight']
    effects=dict(support=.5*((ps-ss)+(pp-sp)),weight=.5*((sp-ss)+(pp-ps)),
        interaction=pp-ps-sp+ss,total=pp-ss)
    errors['factorial_identity']=float((effects['support']+effects['weight']-effects['total']).abs().max())
    assert errors['factorial_identity']<1e-12
    decomposition={k:{group:grouped(v,ql,e['paired'],mask) for group,mask in e['groups'].items()} for k,v in effects.items()}
    evidence=dict(results=results,selection=selection,observations=observations,effects=effects,
        paths=e['paths'],labels=ql,paired=e['paired'],alternates=e['alternates'],truth=e['truth'],groups=e['groups'])
    torch.save(evidence,O/(split+'-evidence.pt'))
    raw=O/(split+'-raw.pt');torch.save({k:v.cpu() for k,v in queries.items()},raw)
    report=dict(id='paired-support-weight-v1',split=split,queries=len(q),gallery_per_query=len(g)-2,
        results=rows,decomposition=decomposition,errors=errors,coverage=coverage,
        mean_support_intersection=float(observations['support_intersection'].double().mean()),
        mean_photo_probability_on_sketch_support=float(observations['photo_probability_on_sketch_support'].mean()),
        dependencies=deps,raw_remote=dict(path=str(raw),sha256=sha(raw),bytes=raw.stat().st_size),
        source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
        full_benchmark=False,diagnostic_only=True,deployable=False,training=False,gradients=False,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])
