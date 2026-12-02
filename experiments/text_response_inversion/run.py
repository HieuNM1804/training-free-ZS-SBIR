"""Test a linear algebraic text decoder without gradient or benchmark fitting."""
from pathlib import Path
import hashlib,json,os,re,sys,time,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'text-response-inversion-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from predict import load_model
from ablation_protocol import protocol
from diagnostics import per_query_metrics
from native_posterior import NativePosterior

@torch.inference_mode()
def main(split):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();official=protocol();q,g,ql,gl,coverage=load_split(split)
    sample=torch.load(P/'last-block-causal-v1'/(split+'-features.pt'),weights_only=True)
    indices=sample['indices'];paths=sample['paths'];q=q[indices];ql=ql[indices]
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    source=normalize(bank['source'].double(),dim=-1);target=normalize(bank['target'].double(),dim=-1)
    centered=target-target.mean(0,keepdim=True)
    inverse=torch.linalg.pinv(centered,rtol=max(centered.shape)*torch.finfo(torch.float64).eps)
    dual=inverse.T
    residual=float((centered@inverse@centered-centered).abs().max());assert residual<1e-10
    spectrum=torch.linalg.svdvals(centered)
    geometries={'raw_text_barycenter':target,'centered_text_barycenter':centered,'canonical_dual':dual}
    self_response={}
    for name,t in geometries.items():
        responses=normalize(t,dim=-1)@target.T
        self_response[name]=dict(self_top1=float((responses.argmax(-1)==torch.arange(601,device='cuda')).double().mean()),
            average_norm=float(t.norm(dim=-1).mean()),diagonal_mean=float(responses.diag().mean()))
    constants=torch.load(B/'constants.pt',weights_only=True,map_location='cuda')
    reference=NativePosterior(constants,bank['source'].float(),100.)
    scores=normalize(q.double(),dim=-1)@source.T;values,ids=scores.topk(8,dim=-1)
    p=torch.zeros_like(scores).scatter_(1,ids,(100*values).softmax(-1))
    conditions={'native_posterior':reference(q)}
    conditions.update({name:normalize(p@t,dim=-1).float() for name,t in geometries.items()})
    # Labels enter only after deployable query construction.
    words=json.loads((B/'words.json').read_text());classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    canon=lambda s:re.sub('[^a-z0-9]','',s.lower());lookup={canon(w):i for i,w in enumerate(words)}
    truth=torch.tensor([lookup.get(canon(classes[i]),-1) for i in ql.tolist()],device='cuda');covered=truth>=0
    groups={'covered_top1':covered&(ids[:,0]==truth),'covered_ranks2_8':covered&(ids==truth[:,None]).any(-1)&(ids[:,0]!=truth),
        'covered_missing_top8':covered&~(ids==truth[:,None]).any(-1),'uncovered':~covered}
    for name,t in geometries.items():
        z=conditions[name].clone();z[covered]=normalize(t[truth[covered]],dim=-1).float()
        conditions[name+'_oracle']=z
    metric=per_query_metrics();rows=[];saved={}
    for name,query in conditions.items():
        ap,pr,mk,pk=metric(query,g,ql,gl,split)
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,oracle=name.endswith('oracle'),groups={})
        for k,mask in groups.items():
            mask=mask.cpu();row['groups'][k]=dict(count=int(mask.sum()),mAP=float(ap[mask].mean()) if mask.any() else None)
        rows.append(row);saved[name]=dict(ap=ap,precision=pr);print('RESULT',split,json.dumps(row),flush=True)
    report=dict(split=split,sampled_queries=len(q),gallery=len(g),full_benchmark=False,diagnostic_only=True,results=rows,
        self_response=self_response,pseudoinverse_error=residual,condition_number=float(spectrum[0]/spectrum[-1]),
        protocol=official,coverage=coverage,training=False,gradients=False,augmentation=False,ensemble=False,
        gallery_input_to_method=False,labels_input_to_method=False,oracle_conditions_labeled=True,parameters_selected_on_unseen=False,seconds=time.time()-start)
    torch.save(dict(results=saved,paths=paths,indices=indices),O/(split+'-ap.pt'))
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('COMPLETE',split,flush=True)
if __name__=='__main__':main(sys.argv[1])
