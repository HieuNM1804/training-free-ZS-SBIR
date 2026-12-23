"""Confirm the k sweep without logit scaling using the original evaluator."""
from pathlib import Path
import hashlib,json,sys,time,torch
from original_data import load_split,_retrieval_metrics
from tuned_rotation_query import TunedRotationQuery
from ablation_protocol import protocol
from run_manifest import capture
P=Path('/kaggle/working/clip-rank');O=P/'beta-one-k-search-v1'

@torch.inference_mode()
def main(split):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    official=protocol();source=capture(O,split,__file__)
    old=P/'rotation-no-wordnet-full-v1';build=json.loads((old/'construction.json').read_text())
    assert hashlib.sha256((old/'constants.pt').read_bytes()).hexdigest()==build['constants_sha256']
    constants=torch.load(old/'constants.pt',map_location='cuda',weights_only=True)
    rows=[json.loads(p.read_text()) for p in (P/'unseen-tuning-601-v3/results').glob('*.json')]
    rows=sorted([r for r in rows if r['split']==split and r['beta']==1],key=lambda r:-r['mAP'])
    assert sorted(r['k'] for r in rows)==[2,4,8,16,32,64,128]
    q,g,ql,gl,coverage=load_split(split);assert coverage==rows[0]['coverage']
    assert (len(q),len(g))=={'sketchy_1':(14179,17100),'sketchy_2':(12694,12552),'tuberlin':(2130,27262)}[split]
    checked={};margin=0.0002
    while True:
        candidates=[r for r in rows if r in rows[:2] or rows[0]['mAP']-r['mAP']<=margin]
        pending=[r for r in candidates if r['k'] not in checked]
        if not pending:break
        for row in pending:
            model=TunedRotationQuery(constants,k=row['k'],beta=1);query=model(q)
            ap,pr,mk,pk=_retrieval_metrics(query,g,ql,gl,split)
            checked[row['k']]=dict(k=row['k'],beta=1,mAP=float(ap),precision=float(pr),map_k=mk,p_k=pk,search_mAP=row['mAP'],original_evaluator=True)
            print('EXACT_BETA_ONE',split,json.dumps(checked[row['k']]),flush=True)
        margin=max(margin,2*max(abs(r['mAP']-r['search_mAP']) for r in checked.values()))
    best=min(checked.values(),key=lambda r:(-r['mAP'],-r['precision'],r['k']))
    model=TunedRotationQuery(constants,k=best['k'],beta=1);query=model(q)
    assert torch.allclose(query[:17],torch.cat([model(row[None]) for row in q[:17]]),atol=1e-6,rtol=1e-6)
    report=dict(split=split,best=best,exact_candidates=list(checked.values()),search_rows=rows,
        queries=len(q),gallery=len(g),coverage=coverage,protocol=official,source_bundle_sha256=source,
        constants_sha256=build['constants_sha256'],vocabulary_size=601,wordnet_used=False,
        sketch_residual_weight=0.0,transport_weight=0.1,full_benchmark=True,
        training=False,gradient=False,unseen_labels_used_for_selection=True,strict_zero_shot=False,
        gallery_input_to_method=False,labels_input_to_method=False)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
if __name__=='__main__':main(sys.argv[1])
