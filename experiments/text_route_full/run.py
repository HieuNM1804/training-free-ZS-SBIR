"""Full original KD-SBIR metrics for one frozen text route intervention."""
from pathlib import Path
import hashlib,json,os,sys,time,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'text-route-full-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split,_retrieval_metrics
from predict import load_model
from ablation_protocol import protocol
from native_posterior import NativePosterior

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    official=protocol();q,g,ql,gl,coverage=load_split(split)
    construction=json.loads((P/'text-route-v1/construction.json').read_text())
    assert construction['errors']['public_bank']==0
    bank_path=P/'text-route-v1/banks.pt';bank_hash=hashlib.sha256(bank_path.read_bytes()).hexdigest()
    source=torch.load(bank_path,map_location='cuda',weights_only=True)['banks']['no_template_value']
    constants=torch.load(B/'constants.pt',map_location='cuda',weights_only=True)
    raw=torch.load(B/'raw-text-bank.pt',map_location='cuda',weights_only=True)
    candidate=NativePosterior(constants,normalize(source.double(),dim=-1),100.)
    native=NativePosterior(constants,raw['source'],100.)
    output=candidate(q)
    single=torch.cat([candidate(x[None]) for x in q[:17]])
    errors=dict(batch=float((output[:17]-single).abs().max()),order=float((output[:17]-candidate(q[:17].flip(0)).flip(0)).abs().max()))
    assert max(errors.values())<1e-6
    baseline=load_model('cuda');reference=next(x for x in json.loads((B/'reference-results.json').read_text()) if x['split']==split)
    ba,bp,mk,pk=_retrieval_metrics(baseline(q),g,ql,gl,split)
    assert (len(q),len(g))==(reference['queries'],reference['gallery'])
    assert float(ba)==reference['mAP'] and float(bp)==reference['precision']
    na,np,_,_=_retrieval_metrics(native(q),g,ql,gl,split)
    nr={'sketchy_1':.6729541420936584,'sketchy_2':.6786208748817444,'tuberlin':.6771629452705383}[split]
    assert abs(float(na)-nr)<1e-6
    ap,pr,_,_=_retrieval_metrics(output,g,ql,gl,split)
    result=dict(split=split,queries=len(q),gallery=len(g),full_benchmark=True,official_evaluator=True,inductive=True,mAP=float(ap),precision=float(pr),map_k=mk,p_k=pk,baseline_mAP=float(ba),native_posterior_mAP=float(na),delta_native=float(ap-na),baseline_exact=True,native_reference_error=abs(float(na)-nr),errors=errors,coverage=coverage,protocol=official,bank_sha256=bank_hash,construction=construction,training=False,gradients=False,augmentation=False,ensemble=False,selection_uses_prior_unseen_diagnostics=True,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(result,indent=2));print('FULL_RESULT',json.dumps(result),flush=True)

if __name__=='__main__':main(sys.argv[1])
