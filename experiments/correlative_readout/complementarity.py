"""Label-aware diagnostics only: do the two readouts fail on different queries?"""
from pathlib import Path
import json,os,sys,torch
P=Path('/kaggle/working/clip-rank');O=P/'correlative-readout-v1';B=P/'baseline-k8-sum-branch/package'
sys.path.insert(0,str(B));sys.path.insert(0,str(P/'text-mmr-source'))
os.environ['SBIR_DATA_ROOT']=str(P)
from predict import load_model
from original_data import load_split
from diagnostics import per_query_metrics

@torch.inference_mode()
def main(split):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    _,gallery,ql,gl,coverage=load_split(split)
    bundle=torch.load(O/(split+'-features.pt'),weights_only=True)
    model=load_model('cuda');metric=per_query_metrics();aps={};ids={}
    for name in ['native_cls','correlative_pool']:
        features=bundle['features'][name].cuda();query=model(features)
        aps[name]=metric(query,gallery,ql,gl,split)[0]
        q=torch.nn.functional.normalize(features.double(),dim=-1)
        q=torch.nn.functional.normalize(q-(q@model.domain)@model.domain.T,dim=-1)
        q=torch.nn.functional.normalize(q-(q@model.common)@model.common.T,dim=-1)
        q=torch.nn.functional.normalize((q@model.input_basis)*model.input_scale,dim=-1)
        ids[name]=(q@model.atoms.T).topk(8,dim=-1).indices.cpu()
    a=aps['native_cls'];b=aps['correlative_pool'];delta=b-a
    overlap=(ids['native_cls'][:,:,None]==ids['correlative_pool'][:,None,:]).any(-1).float().mean(-1)
    same=ids['native_cls'][:,0]==ids['correlative_pool'][:,0]
    report=dict(split=split,queries=len(a),baseline_mAP=float(a.mean()),alternative_mAP=float(b.mean()),
        oracle_best_readout_mAP=float(torch.maximum(a,b).mean()),
        oracle_gain_over_baseline=float(torch.maximum(a,b).mean()-a.mean()),
        alternative_better_queries=int((delta>1e-6).sum()),alternative_worse_queries=int((delta< -1e-6).sum()),
        top_one_agreement=float(same.float().mean()),top_eight_overlap=float(overlap.mean()),
        diagnostic_only=True,oracle_is_not_an_inference_method=True,labels_used_for_analysis_only=True)
    report['agreement_groups']=[dict(agree=flag,count=int((same==flag).sum()),
        baseline_ap=float(a[same==flag].mean()),alternative_ap=float(b[same==flag].mean())) for flag in [False,True]]
    (O/(split+'-complementarity.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
if __name__=='__main__':main(sys.argv[1])
