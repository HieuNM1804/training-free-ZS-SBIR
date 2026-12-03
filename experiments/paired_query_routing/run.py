from pathlib import Path
import hashlib,json,os,sys,time
import torch
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'paired-query-routing-v1';PRE=P/'paired-reference-semantics-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from original_data import load_split
from native_posterior import NativePosterior
from vector_query import vector_query
from diagnostics import per_query_metrics
from analysis import grouped,posterior
from reader import Reader
from extraction import encode,digest
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=json.loads((B/'config.json').read_text());deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())[split]
    for suffix,h in deps.items():assert sha(PRE/(split+suffix))==h
    for name in ['raw-text-bank.pt','constants.pt','words.json']:assert sha(B/name)==cfg['assets'][name]
    e=torch.load(PRE/(split+'-evidence.pt'),weights_only=True,map_location='cpu')
    cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True,map_location='cpu');assert cache['paths']==e['paths']
    _,g,ql,gl,coverage=load_split(split);ql=ql[e['indices']];assert torch.equal(ql,e['labels'])
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    assert digest(model)==cfg['clip_parameter_sha256'];reader=Reader(model)
    sketch,sketch_checks=encode(reader,e['paths'],cache['native'],'sketch')
    unique=torch.cat([e['paired'],e['alternates']]).unique(sorted=True)
    photos,photo_checks=encode(reader,[e['photo_paths'][i] for i in unique.tolist()],g[unique].cpu(),'photo')
    index={int(j):i for i,j in enumerate(unique)}
    reference=photos['query'][torch.tensor([index[int(j)] for j in e['paired']])]
    other=photos['query'][torch.tensor([index[int(j)] for j in e['alternates']])]
    head_perm=torch.randperm(12,generator=torch.Generator().manual_seed(137)).cuda()
    value_perm=torch.randperm(49,generator=torch.Generator().manual_seed(137)).cuda()
    features={'native':sketch['native']};parts={};observations={};routing_checks={}
    for lo in range(0,len(ql),32):
        hi=min(lo+32,len(ql));data={k:v[lo:hi].cuda() for k,v in sketch.items()}
        rq=reference[lo:hi].cuda();oq=other[lo:hi].cuda()
        conditions=dict(reference_query=(rq,None),same_class_query=(oq,None),
            reference_query_permuted_heads=(rq[:,head_perm],None),reference_query_permuted_values=(rq,value_perm))
        for name,(query,permutation) in conditions.items():
            value,attention=reader.route(data,query,permutation);parts.setdefault(name,[]).append(value.cpu())
            observations.setdefault(name,[]).append((-(attention*attention.clamp_min(1e-30).log()).sum(-1)).cpu())
            if lo==0:
                reversed_data={k:v.flip(0) for k,v in data.items()};single_data={k:v[:1] for k,v in data.items()}
                rev,_=reader.route(reversed_data,query.flip(0),permutation)
                one,_=reader.route(single_data,query[:1],permutation)
                err=max(float((value-rev.flip(0)).abs().max()),float((value[:1]-one).abs().max()))
                assert err<1e-5,(name,err);routing_checks[name]=err
    features.update({k:torch.cat(v) for k,v in parts.items()})
    assert digest(model)==cfg['clip_parameter_sha256'] and all(p.grad is None and not p.requires_grad for p in model.parameters())
    reader.close();del model,reader
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    base=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
    queries={};selection={};recognition={};covered=e['truth']>=0
    for name,value in features.items():
        dense,ids,weights=posterior(value.cuda(),bank['source']);queries[name]=vector_query(base,q=sketch['native'].cuda(),probabilities=dense)
        selection[name]=dict(ids=ids.cpu(),weights=weights.cpu())
        recognition[name]=dict(top1=float((ids.cpu()[covered,0]==e['truth'][covered]).double().mean()),
            top8=float((ids.cpu()[covered]==e['truth'][covered,None]).any(-1).double().mean()))
    metric=per_query_metrics();results={};rows={}
    for name,query in queries.items():
        aps=[];prs=[]
        for i in range(len(ql)):
            keep=torch.ones(len(g),dtype=torch.bool);keep[e['paired'][i]]=False;keep[e['alternates'][i]]=False
            ap,pr,mk,pk=metric(query[i:i+1],g[keep],ql[i:i+1],gl[keep],split);aps.append(ap);prs.append(pr)
        ap=torch.cat(aps).cpu();precision=torch.cat(prs).cpu();results[name]=dict(ap=ap,precision=precision)
        if name=='native':
            old=e['results']['diagnostic_two_oracle_photos_removed']['native_dense_replay']
            assert torch.equal(ap,old['ap']) and torch.equal(precision,old['precision'])
        delta=ap-results['native']['ap']
        rows[name]=dict(mAP=float(ap.mean()),precision=float(precision.mean()),recognition=recognition[name],
            delta={group:grouped(delta,ql,e['paired'],mask) for group,mask in e['groups'].items()})
        print('RESULT',split,name,float(ap.mean()),float(delta.mean()),flush=True)
    primary=rows['reference_query'];controls=['reference_query_permuted_heads','reference_query_permuted_values']
    passed=(primary['delta']['all']['mean']>0 and primary['delta']['all']['class_macro']>0 and
        recognition['reference_query']['top8']>recognition['native']['top8'] and
        all(primary['mAP']>rows[k]['mAP'] for k in controls))
    torch.save(dict(results=results,selection=selection,labels=ql,groups=e['groups'],truth=e['truth'],
        paired=e['paired'],alternates=e['alternates'],paths=e['paths'],features=features,
        observations={k:torch.cat(v) for k,v in observations.items()}),O/(split+'-evidence.pt'))
    raw=O/(split+'-raw.pt');torch.save(dict(sketch=sketch,photo_queries=photos['query'],photo_ids=unique,
        queries={k:v.cpu() for k,v in queries.items()}),raw)
    report=dict(id='paired-query-routing-v1',split=split,queries=len(ql),gallery_per_query=len(g)-2,results=rows,
        gate_passed=passed,encoding_checks=dict(sketch=sketch_checks,photo=photo_checks),routing_checks=routing_checks,
        dependencies=deps,parameter_sha256=cfg['clip_parameter_sha256'],parameters_unchanged=True,
        raw_remote=dict(path=str(raw),sha256=sha(raw),bytes=raw.stat().st_size),
        source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
        diagnostic_only=True,deployable=False,full_benchmark=False,training=False,gradients=False,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,'GATE',passed,flush=True)

if __name__=='__main__':main(sys.argv[1])
