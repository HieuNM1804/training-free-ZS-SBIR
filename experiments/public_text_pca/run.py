"""Evaluate fixed text PCA against established text-mediated retrieval controls."""
from pathlib import Path
import hashlib,json,os,sys,time,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'public-text-pca-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
from ablation_protocol import protocol

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    _,g,ql,gl,coverage=load_split(split)
    sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
    image=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)
    assert image['paths']==sample['paths'];q=image['native'].cuda();ql=ql[sample['indices']]
    raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    constants=torch.load(B/'constants.pt',weights_only=True,map_location='cuda')
    native=NativePosterior(constants,raw['source'],100.)
    route=torch.load(P/'text-route-v1/banks.pt',weights_only=True,map_location='cuda')['banks']['no_template_value']
    template=NativePosterior(constants,normalize(route.double(),dim=-1),100.)
    construction=json.loads((O/'construction.json').read_text())
    assert hashlib.sha256((O/'axes.pt').read_bytes()).hexdigest()==construction['axes_sha256']
    axes=torch.load(O/'axes.pt',weights_only=True,map_location='cuda')
    pairs=dict(native_posterior=(native(q),g),template_value_removed=(template(q),g),raw_image=(q,g))
    for name,basis in axes.items():
        pairs[name+'_pca256']=(normalize(q.double()@basis,dim=-1).float(),normalize(g.double()@basis,dim=-1).float())
    metric=per_query_metrics();rows=[];saved={}
    for name,(query,gallery) in pairs.items():
        ap,pr,mk,pk=metric(query,gallery,ql,gl,split)
        saved[name]=dict(ap=ap,precision=pr);delta=ap-saved['native_posterior']['ap']
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=float(delta.mean()),paired_se=float(delta.std()/1024**.5))
        rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
    old=json.loads((P/'text-route-v1'/(split+'.json')).read_text())
    ref=next(x for x in old['results'] if x['condition']=='no_template_value')['mAP']
    assert abs(rows[1]['mAP']-ref)<1e-6
    r=dict(split=split,queries=1024,gallery=len(g),full_benchmark=False,inductive=True,diagnostic_only=True,results=rows,coverage=coverage,protocol=protocol(),construction=construction,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(r,indent=2))
    torch.save(dict(results=saved,indices=sample['indices'],paths=sample['paths']),O/(split+'-evidence.pt'))

if __name__=='__main__':main(sys.argv[1])
