"""Full matched-index diagnostic. Marginal readouts are not final candidates."""
from pathlib import Path
import sys,json,torch
from lean_index import LeanPublicIndex
from matched_readout import MatchedReadout
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-matched-readout'
sys.path.insert(0,str(P/'contour-occupancy'));import data

@torch.inference_mode()
def run(split):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes);del classes
    q=q[:,0].cuda();g=g.cuda()
    index=LeanPublicIndex.load(P/'public-lean-index'/(split+'-index.pt'))
    reference=torch.load(P/'public-lean-index'/(split+'.pt'),weights_only=True)
    reports={};saved={'query_labels':ql,'gallery_labels':gl}
    for mode in ['reference','maximum_names_only','single_text','marginal_selected','marginal_all']:
        method=MatchedReadout(index,mode)
        rows=torch.linspace(0,len(q)-1,32).long().cuda()
        score=method.score(q[rows]);single=torch.cat([method.score(q[i:i+1]) for i in rows.tolist()])
        assert torch.equal(score,single)
        assert torch.equal(method.score(q[rows.flip(0)]),score.flip(0))
        ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
        if mode=='reference':assert torch.equal(ap,reference['ap']) and torch.equal(pr,reference['precision'])
        saved[mode+'_ap']=ap;saved[mode+'_precision']=pr
        reports[mode]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),
            'delta_mAP':float((ap-reference['ap']).mean()*100),'singleton_error':0.,
            'query_order_error':0.,'independence_queries':32,**check}
        (O/(split+'-progress.json')).write_text(json.dumps(reports))
        torch.save(saved,O/(split+'.pt'));print(split,mode,reports[mode],flush=True)
    report={'split':split,'queries':len(q),'gallery':len(g),'reports':reports,
        'diagnostic_only':True,'matched_index':True,'target_labels_in_inference':False,
        'index_path':str(P/'public-lean-index'/(split+'-index.pt'))}
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    for split in sys.argv[1:]:run(split)
