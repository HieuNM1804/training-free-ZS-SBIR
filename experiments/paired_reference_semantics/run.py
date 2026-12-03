"""Privileged source-photo diagnostic. None of the oracle queries is deployable."""
from pathlib import Path
import hashlib,json,os,re,sys,time
import torch
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'paired-reference-semantics-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from native_posterior import NativePosterior
from vector_query import vector_query
from norm_data import gallery_paths,sha
from diagnostics import per_query_metrics
from analysis import posterior,grouped,sibling_summary


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    assert split in ['sketchy_1','sketchy_2']
    cfg=json.loads((B/'config.json').read_text())
    for name in ['raw-text-bank.pt','constants.pt','words.json']:assert sha(B/name)==cfg['assets'][name]
    rolepath=P/'concept-roles-v1'/(split+'-evidence.pt')
    deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())
    assert sha(rolepath)==deps['concept_roles'][split]
    roles=torch.load(rolepath,weights_only=True,map_location='cpu')
    cache=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True,map_location='cpu')
    assert cache['paths']==roles['paths'];q=cache['native'].cuda();_,g,ql,gl,coverage=load_split(split);ql=ql[roles['indices']]
    paths,features=gallery_paths(split);assert torch.equal(features,g.cpu())
    lookup={}
    for j,path in enumerate(paths):
        p=Path(path);lookup.setdefault((p.parent.name,p.stem),[]).append(j)
    paired=[];alternates=[]
    for i,path in enumerate(cache['paths']):
        p=Path(path);matches=lookup.get((p.parent.name,re.sub(r'-[0-9]+$','',p.stem)),[])
        assert len(matches)==1,(path,matches);j=matches[0];assert gl[j]==ql[i];paired.append(j)
        candidates=((gl==ql[i])& (torch.arange(len(g))!=j)).nonzero().flatten().tolist()
        alternates.append(min(candidates,key=lambda k:hashlib.sha256((path+'|'+paths[k]).encode()).hexdigest()))
    paired=torch.tensor(paired);alternates=torch.tensor(alternates);assert (paired!=alternates).all()
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    base=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
    cases=dict(native_dense_replay=(q,bank['source']),reference_target=(g[paired],bank['target']),
        reference_source=(g[paired],bank['source']),same_class_other_target=(g[alternates],bank['target']))
    queries={'native':base(q)};selection={}
    for name,(features,text) in cases.items():
        probabilities,ids,weights=posterior(features,text);queries[name]=vector_query(base,q,probabilities)
        selection[name]=dict(ids=ids.cpu(),weights=weights.cpu())
    assert torch.equal(selection['native_dense_replay']['ids'],roles['ids'])
    replay_error=float((queries['native']-queries['native_dense_replay']).abs().max())
    assert replay_error<1e-6,replay_error
    print('PAIRS',split,len(q),'UNIQUE_REFERENCES',paired.unique().numel(),flush=True)
    truth=roles['truth'];covered=truth>=0
    native_correct=selection['native_dense_replay']['ids'][:,0]==truth
    photo_correct=selection['reference_target']['ids'][:,0]==truth
    groups=dict(all=torch.ones(len(q),dtype=torch.bool),covered=covered,uncovered=~covered,
        sketch_wrong_photo_correct=covered&~native_correct&photo_correct,
        sketch_correct_photo_wrong=covered&native_correct&~photo_correct,
        both_wrong=covered&~native_correct&~photo_correct,both_correct=covered&native_correct&photo_correct)
    recognition={}
    for name,v in selection.items():
        ids=v['ids'];correct=ids[:,0]==truth;top8=(ids==truth[:,None]).any(-1)
        recognition[name]=dict(top1=grouped(correct.double(),ql,paired,covered),
            top8=grouped(top8.double(),ql,paired,covered),
            native_word_agreement=float((ids[:,0]==selection['native_dense_replay']['ids'][:,0]).double().mean()))
    metric=per_query_metrics();results={};rows={};all_indices=torch.arange(len(g))
    for scope in ['official_full_gallery','diagnostic_two_oracle_photos_removed']:
        saved={};rows[scope]={}
        for name,query in queries.items():
            if scope=='official_full_gallery':ap,precision,mk,pk=metric(query,g,ql,gl,split)
            else:
                ap_rows=[];pr_rows=[]
                for i in range(len(q)):
                    keep=(all_indices!=paired[i])&(all_indices!=alternates[i])
                    a,b,mk,pk=metric(query[i:i+1],g[keep],ql[i:i+1],gl[keep],split)
                    ap_rows.append(a);pr_rows.append(b)
                ap=torch.cat(ap_rows);precision=torch.cat(pr_rows)
            saved[name]=dict(ap=ap.cpu(),precision=precision.cpu())
            delta=saved[name]['ap']-saved['native']['ap']
            rows[scope][name]=dict(mAP=float(ap.mean()),precision=float(precision.mean()),map_k=mk,p_k=pk,
                delta={group:grouped(delta,ql,paired,mask) for group,mask in groups.items()})
            print('RESULT',split,scope,name,float(ap.mean()),float(delta.mean()),flush=True)
        results[scope]=saved
    # The source-photo transfer remains an oracle diagnostic, regardless of its score.
    torch.save(dict(results=results,paths=cache['paths'],photo_paths=paths,paired=paired,alternates=alternates,
        labels=ql,truth=truth,groups=groups,selection=selection,indices=roles['indices']),O/(split+'-evidence.pt'))
    raw=O/(split+'-raw.pt');torch.save(dict(queries={k:v.cpu() for k,v in queries.items()}),raw)
    r=dict(id='paired-reference-semantics-v1',split=split,queries=len(q),gallery=len(g),results=rows,
        recognition=recognition,groups={k:int(v.sum()) for k,v in groups.items()},
        siblings=sibling_summary(selection['native_dense_replay']['ids'],paired),unique_reference_photos=int(paired.unique().numel()),
        coverage=coverage,native_dense_query_max_error=replay_error,
        role_sha256=sha(rolepath),raw_remote=dict(path=str(raw),sha256=sha(raw),bytes=raw.stat().st_size),
        source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
        training=False,gradients=False,full_benchmark=False,diagnostic_only=True,deployable=False,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(r,indent=2));print('COMPLETE',split,flush=True)


if __name__=='__main__':main(sys.argv[1])
