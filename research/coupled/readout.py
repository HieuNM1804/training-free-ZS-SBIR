from pathlib import Path
import sys,json
import torch
P=Path('/kaggle/working/clip-rank');O=P/'coupled-tree-inference-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from hierarchy import means
from metrics import evaluate

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp=(100*q.cuda()@d.T).softmax(-1).mean(1);gp=(100*g.cuda()@p.T).softmax(-1)
    saved=torch.load(O/(split+'.pt'),weights_only=True);sel=saved['selected']
    results={};values={}
    for name in ('budget','independent','coupled','word_shuffle'):
        qc,gc=saved['partitions'][name]
        primary=(means(qp,qc)@means(gp,gc).T)[qc[sel].cuda()][:,gc.cuda()]
        ap,precision,check=evaluate(qp[sel],gp,ql[sel],gl,split,primary)
        if name in ('budget','independent'):assert float((ap-saved[name+'_ap']).abs().max())<2e-6
        results[name]=dict(**data.summary(ap,precision,saved['baseline_ap']),verification=check)
        values[name+'_ap']=ap;values[name+'_precision']=precision
    torch.save(values,O/(split+'-readout.pt'))
    (O/(split+'-readout.json')).write_text(json.dumps(dict(split=split,reports=results,
        post_result_diagnostic=True,construction_unchanged=True,gradients=False,training=False),indent=2))
    print(split,json.dumps(results),flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
