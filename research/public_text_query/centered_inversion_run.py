"""Full benchmark evaluation of GR-CLIP-inspired centered source inversion."""
from pathlib import Path
import sys,json,torch,hashlib
from lean_index import LeanPublicIndex
from centered_inversion import CenteredInversion
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-centered-inversion-v19-v2'
sys.path.insert(0,str(P/'contour-occupancy'));import data

@torch.inference_mode()
def run(split):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    root=P/'public-lean-index-v19';path=root/(split+'-index.pt')
    audit=json.loads((root/(split+'.json')).read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==audit['index_sha256']
    index=LeanPublicIndex.load(path)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes);del classes
    q=q[:,0].cuda();g=g.cuda();reports={};saved={}
    strengths=[.25,.5,.75,1.]
    methods=[('baseline',index)]+[(f'inductive_gallery_center_{a}',CenteredInversion(index,g.mean(0),a)) for a in strengths]+[('diagnostic_transductive_sketch_center',CenteredInversion(index,q.mean(0),1.))]
    for key,method in methods:
        rows=torch.linspace(0,len(q)-1,64).long().cuda();sample=q[rows]
        batch=method.score(sample)
        singleton=torch.cat([method.score(sample[i:i+1]) for i in range(len(sample))])
        assert torch.equal(batch,singleton)
        assert torch.equal(batch,method.score(sample.flip(0)).flip(0))
        ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
        saved[key+'_ap']=ap;saved[key+'_precision']=pr
        reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),
                     'singleton_error':0.,'query_order_error':0.,'independence_queries':64,**check}
        (O/(split+'-progress.json')).write_text(json.dumps(reports))
        print(split,key,reports[key],flush=True)
    assert torch.equal(saved['baseline_ap'],torch.load(root/(split+'.pt'),weights_only=True)['ap'])
    torch.save(saved,O/(split+'.pt'))
    (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),
      'reports':reports,'query_independent':'only inductive_gallery_center variants and baseline','target_labels_in_inference':False,
      'gradient_enabled':torch.is_grad_enabled(),'index_sha256':audit['index_sha256'],
      'excluded_from_best':['diagnostic_transductive_sketch_center']},indent=2))
if __name__=='__main__':
    for split in sys.argv[1:]:run(split)
