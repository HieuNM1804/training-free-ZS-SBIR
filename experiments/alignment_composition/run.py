"""Fixed class-composition and candidate-norm diagnostics on Kaggle only."""
from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'alignment-composition-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from ablation_protocol import protocol
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
from score_metrics import score_metrics
from subspace_geometry import basis,rotation
from population_geometry import centroids,analyze
from audit_run import run_diagnostics


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    audit=protocol()
    q0,g0,ql_all,gl,coverage=load_split(split)
    previous=P/'subspace-alignment-v1'
    reference=json.loads((previous/(split+'.json')).read_text())
    saved=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=False)
    sel=saved['indices'].long();ql=ql_all[sel]
    q_native=q0[sel]
    assert len(q_native)==len(sel)==1024
    q=normalize(q_native.double(),dim=-1);qa=normalize(q0.double(),dim=-1);g=normalize(g0.double(),dim=-1)
    bank=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
    assert hashlib.sha256((B/'raw-text-bank.pt').read_bytes()).hexdigest()=='c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e'
    target=normalize(bank['target'].double(),dim=-1)
    columns,mu,spectrum=basis(target,50,True)
    model=NativePosterior(torch.load(B/'constants.pt',map_location='cuda',weights_only=True),bank['source'],100.0)
    metrics=per_query_metrics();precomputed=score_metrics()
    ids=torch.arange(len(sel));records=[];aps={};precisions={};norms={}
    def evaluate(name,blocks,no_gallery_norm=False):
        ap=torch.empty(len(sel));pr=torch.empty(len(sel))
        for indices,x,y in blocks:
            if no_gallery_norm:
                scores=(normalize(x,dim=-1)@y.T).float()
                assert float(scores.abs().max())<=1.000001
                aa,pp,mk,pk=precomputed(scores,y.float(),ql[indices],gl,split)
            elif name=='native_posterior':
                aa,pp,mk,pk=metrics(x,y,ql[indices],gl,split)
            else:
                aa,pp,mk,pk=metrics(normalize(x,dim=-1).float(),normalize(y,dim=-1).float(),ql[indices],gl,split)
            ap[indices]=aa;pr[indices]=pp
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk)
        if aps:
            delta=ap-aps['native_posterior'];row.update(delta_native=float(delta.mean()),paired_se=float(delta.std()/len(delta)**.5))
        records.append(row);aps[name]=ap;precisions[name]=pr
        print('RESULT',split,json.dumps(row),flush=True)
    native=model(q_native)
    evaluate('native_posterior',[(ids,native,g0)])
    check=torch.stack([torch.nn.functional.cosine_similarity(v[None],g0,dim=-1).cpu() for v in native[:16]])
    checked=precomputed(check,g0,ql[:16],gl,split)[0]
    assert torch.equal(checked,aps['native_posterior'][:16]),'Metric adapter differs'
    run_diagnostics(locals())


if __name__=='__main__':main(sys.argv[1])
