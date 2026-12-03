"""All numerical analysis runs on Kaggle; labels enter only grouped diagnostics."""
from pathlib import Path
from collections import defaultdict, Counter
import hashlib, json, os, sys, time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'text-compression-audit-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from query import Baseline
from native_posterior import NativePosterior
from original_data import load_split
from ablation_protocol import protocol


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def groups(ids, labels, representations):
    buckets=defaultdict(list)
    for i,key in enumerate(ids.sort(-1).values.tolist()):buckets[tuple(key)].append(i)
    repeated=[(key,ix) for key,ix in buckets.items() if len(ix)>1]
    duplicate_count=sum(len(ix) for _,ix in repeated);ambiguous=[];errors=0;pair_count=0;cross_count=0
    sums={name:dict(all=0.,same=0.,cross=0.) for name in representations}
    max_unweighted_error=0.
    for key,ix in repeated:
        labs=labels[ix];counts=Counter(labs.tolist());n=len(ix);total=n*(n-1)//2
        same=sum(v*(v-1)//2 for v in counts.values());cross=total-same
        errors+=n-max(counts.values());pair_count+=total;cross_count+=cross
        if len(counts)>1:ambiguous.append(dict(ids=list(key),indices=ix,labels=labs.tolist(),counts=dict(counts)))
        for name,matrix in representations.items():
            a=matrix[ix].double();norm2=a.square().sum()
            all_cos=float((a.sum(0).square().sum()-norm2)/2)
            same_cos=0.
            for c in counts:
                v=a[labs==c];same_cos+=float((v.sum(0).square().sum()-v.square().sum())/2)
            sums[name]['all']+=all_cos;sums[name]['same']+=same_cos;sums[name]['cross']+=all_cos-same_cos
            if name=='unweighted_text':max_unweighted_error=max(max_unweighted_error,float((a-a[:1]).abs().max()))
    assert max_unweighted_error<1e-6
    for row in sums.values():
        for name,count in [('all',pair_count),('same',pair_count-cross_count),('cross',cross_count)]:
            row[name]=None if not count else 1-row[name]/count
    return dict(queries=len(ids),distinct_supports=len(buckets),singleton_queries=len(ids)-duplicate_count,
        repeated_supports=len(repeated),duplicate_queries=duplicate_count,duplicate_fraction=duplicate_count/len(ids),
        mixed_class_supports=len(ambiguous),queries_in_mixed_class_supports=sum(len(x['indices']) for x in ambiguous),
        support_lookup_min_errors=errors,support_lookup_accuracy=1-errors/len(ids),
        duplicate_only_lookup_accuracy=None if duplicate_count==0 else 1-errors/duplicate_count,
        pair_count=pair_count,same_class_pairs=pair_count-cross_count,cross_class_pairs=cross_count,
        cross_class_pair_fraction=None if pair_count==0 else cross_count/pair_count,
        mean_pair_cosine_distance=sums,max_unweighted_text_coordinate_error=max_unweighted_error),ambiguous


@torch.inference_mode()
def main():
    start=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=json.loads((B/'config.json').read_text())
    for n in ['constants.pt','raw-text-bank.pt','words.json']:assert sha(B/n)==cfg['assets'][n]
    constants=torch.load(B/'constants.pt',weights_only=True,map_location='cuda')
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda');source=bank['source'].double()
    base=Baseline(constants);posterior=NativePosterior(constants,bank['source'],100.)
    inverse=torch.linalg.pinv(source);singular=torch.linalg.svdvals(source)
    tol=max(source.shape)*torch.finfo(source.dtype).eps*singular[0];rank=int((singular>tol).sum())
    geometry=dict(shape=list(source.shape),rank=rank,condition=float(singular[0]/singular[-1]),
                  singular_min=float(singular[-1]),singular_max=float(singular[0]),
                  left_identity_error=float((inverse@source-torch.eye(512,device='cuda')).abs().max()),
                  reconstruction_identity_error=float((source@inverse@source-source).abs().max()))
    assert rank==512 and geometry['left_identity_error']<1e-9
    summaries={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        # Labels returned by audited loader remain unused until all representations are fixed.
        q,g,labels,gl,coverage=load_split(split);del g,gl
        features={k:[] for k in ['native','baseline','posterior','baseline_text','native_text','native_weighted_text']}
        support={k:[] for k in ['baseline','native']};reconstruction=0.;baseline_error=0.;posterior_error=0.
        for x in q.split(128):
            raw=normalize(x.double(),dim=-1);responses=raw@source.T;recovered=responses@inverse.T
            reconstruction=max(reconstruction,float((recovered-raw).abs().max()))
            z=normalize(raw-(raw@base.domain)@base.domain.T,dim=-1)
            z=normalize(z-(z@base.common)@base.common.T,dim=-1)
            z=normalize((z@base.input_basis)*base.input_scale,dim=-1)
            ids=(z@base.atoms.T).topk(8,-1).indices;values,native_ids=responses.topk(8,-1)
            weights=8*(100*values).softmax(-1);transport=(z@base.rotation_left)@base.rotation_right
            def finish(v):return normalize(((v@base.output_basis)*base.output_scale)@base.output_basis.T,dim=-1)
            unweighted=base.target[ids].sum(1);native_unweighted=base.target[native_ids].sum(1)
            weighted=(weights[:,:,None]*base.target[native_ids]).sum(1)
            b=normalize(finish(.9*unweighted+.1*transport),dim=-1).float()
            p=normalize(finish(.9*weighted+.1*transport),dim=-1).float()
            baseline_error=max(baseline_error,float((b-base(x)).abs().max()))
            posterior_error=max(posterior_error,float((p-posterior(x)).abs().max()))
            for k,v in dict(native=raw,baseline=b,posterior=p,baseline_text=finish(unweighted),
                            native_text=finish(native_unweighted),native_weighted_text=finish(weighted)).items():features[k].append(v.cpu())
            support['baseline'].append(ids.cpu());support['native'].append(native_ids.cpu())
        features={k:torch.cat(v) for k,v in features.items()};support={k:torch.cat(v) for k,v in support.items()}
        assert baseline_error==0 and posterior_error==0 and reconstruction<1e-9
        # Evaluation-only label use starts here.
        rows={};collisions={}
        for kind in ['baseline','native']:
            reps=dict(native_visual=features['native'],unweighted_text=features['baseline_text' if kind=='baseline' else 'native_text'],
                      actual_query=features['baseline' if kind=='baseline' else 'posterior'])
            if kind=='native':reps['weighted_text']=features['native_weighted_text']
            rows[kind],collisions[kind]=groups(support[kind],labels,reps)
        report=dict(id='text-compression-audit-v1',split=split,coverage=coverage,results=rows,
            all_response_reconstruction_max_error=reconstruction,baseline_replay_error=baseline_error,
            posterior_replay_error=posterior_error,training=False,gradients=False,inference_changed=False,
            full_benchmark_retrieval=False,protocol=protocol())
        (O/(split+'.json')).write_text(json.dumps(report,indent=2));(O/(split+'-collisions.json')).write_text(json.dumps(collisions))
        torch.save(dict(support=support,labels=labels,features=features),O/(split+'-raw.pt'))
        summaries[split]=report;print('RESULT',json.dumps(report),flush=True)
    summary=dict(id='text-compression-audit-v1',geometry=geometry,splits=summaries,
        source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
        assets=cfg['assets'],training=False,gradients=False,inference_changed=False,seconds=time.time()-start)
    (O/'summary.json').write_text(json.dumps(summary,indent=2));print('GEOMETRY',json.dumps(geometry));print('COMPLETE',flush=True)


if __name__=='__main__':main()
