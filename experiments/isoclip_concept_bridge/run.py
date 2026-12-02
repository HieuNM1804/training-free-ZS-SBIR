"""Full official evaluator with exact baseline and frozen-posterior controls."""
from pathlib import Path
import hashlib,json,os,sys,time,re,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'isoclip-concept-bridge-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split,_retrieval_metrics
from predict import load_model
from ablation_protocol import protocol
from native_posterior import NativePosterior
from query_model import SpectralConceptBridge

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    official=protocol();q,g,ql,gl,coverage=load_split(split)
    construction=json.loads((O/'construction.json').read_text())
    assert hashlib.sha256((O/'maps.pt').read_bytes()).hexdigest()==construction['maps_sha256']
    maps=torch.load(O/'maps.pt',weights_only=True,map_location='cuda')
    constants=torch.load(B/'constants.pt',weights_only=True,map_location='cuda')
    raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    baseline=load_model('cuda');posterior=NativePosterior(constants,raw['source'].float(),construction['logit_scale'])
    candidate=SpectralConceptBridge(constants,maps,construction['logit_scale'])
    query=candidate(q)
    independence=float((query[:17]-torch.cat([candidate(x[None]) for x in q[:17]])).abs().max())
    order_error=float((query[:17]-candidate(q[:17].flip(0)).flip(0)).abs().max())
    assert independence<1e-6 and order_error<1e-6
    ref=next(r for r in json.loads((B/'reference-results.json').read_text()) if r['split']==split)
    ba,bp,mk,pk=_retrieval_metrics(baseline(q),g,ql,gl,split)
    assert float(ba)==ref['mAP'] and float(bp)==ref['precision'],(float(ba),ref['mAP'])
    pa,pp,_,_=_retrieval_metrics(posterior(q),g,ql,gl,split)
    posterior_ref={'sketchy_1':.6729541420936584,'sketchy_2':.6786208748817444,'tuberlin':.6771629452705383}[split]
    assert abs(float(pa)-posterior_ref)<1e-6,(float(pa),posterior_ref)
    ap,pr,_,_=_retrieval_metrics(query,g,ql,gl,split)
    # Name-based measurements are performed after all method outputs are frozen.
    classes=json.loads((P/'sketchy/classes.json').read_text())[split];words=json.loads((B/'words.json').read_text())
    canon=lambda s:re.sub('[^a-z0-9]','',s.lower());lookup={canon(w):i for i,w in enumerate(words)}
    truth=torch.tensor([lookup.get(canon(classes[i]),-1) for i in ql.tolist()],device='cuda');covered=truth>=0
    scores0=normalize(q.double(),dim=-1)@normalize(raw['source'].double(),dim=-1).T
    scores1=normalize(q.double()@maps['image_map'],dim=-1)@maps['source'].T
    diagnostics=[]
    for label,scores in [('native',scores0),('isoclip',scores1)]:
        diagnostics.append(dict(name=label,covered=int(covered.sum()),top1=float((scores.argmax(-1)==truth)[covered].float().mean()),top8=float((scores.topk(8).indices==truth[:,None]).any(-1)[covered].float().mean())))
    result=dict(split=split,mAP=float(ap),precision=float(pr),map_k=mk,p_k=pk,baseline_mAP=float(ba),native_posterior_mAP=float(pa),
        delta_mAP=float(ap-ba),queries=len(q),gallery=len(g),coverage=coverage,protocol=official,full_benchmark=True,official_evaluator=True,
        baseline_control_exact=True,native_posterior_control_error=abs(float(pa)-posterior_ref),query_batch_error=independence,query_order_error=order_error,
        vocabulary_size=601,k=8,wordnet=False,final_residual=0,transport_weight=.1,cutoffs=[150,50],construction=construction,
        training=False,gradients=False,augmentation=False,gallery_input_to_method=False,labels_input_to_method=False,parameters_selected_on_unseen=False,
        concept_diagnostics=diagnostics,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main(sys.argv[1])
