from pathlib import Path
import sys,json,time
import torch
from graph import graph,propagate,direct
from verify import verify
P=Path('/kaggle/working/clip-rank');O=P/'zlap-sbir-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from metrics import evaluate

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();checks=dict(fixture=verify());classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    old=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True);sel=old['selected']
    assert torch.equal(ql[sel],old['query_labels']) and torch.equal(gl,old['gallery_labels'])
    db=torch.load(P/'drawing.pt',weights_only=True).cuda();pb=torch.load(P/'photo.pt',weights_only=True).cuda();q=q.cuda();g=g.cuda()
    nq=(100*q@db.T).softmax(-1).mean(1);ng=(100*g@pb.T).softmax(-1)
    base,pr,checks['baseline']=evaluate(nq[sel],ng,ql[sel],gl,split)
    assert float((base-old['baseline_ap']).abs().max())<2e-6
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl,baseline_ap=base,baseline_precision=pr)
    reports=dict(baseline=data.summary(base,pr,base));q=torch.nn.functional.normalize(q.mean(1),dim=1)
    pairs={};pairs['text_only']=(direct(q,db),direct(g,pb))
    sq,mq,_,_=graph(q,[db],torch.zeros(len(q),device='cuda',dtype=torch.long))
    pq,cq=propagate(sq,601,601);del sq
    sg,mg,_,_=graph(g,[pb],torch.zeros(len(g),device='cuda',dtype=torch.long))
    pg,cg=propagate(sg,601,601);del sg
    pairs['separate']=(pq,pg);checks['separate_graphs']=dict(query=mq,gallery=mg,query_solver=cq,gallery_solver=cg)
    x=torch.cat((q,g));role=torch.cat((torch.zeros(len(q),device='cuda',dtype=torch.long),torch.ones(len(g),device='cuda',dtype=torch.long)))
    sj,mj,_,_=graph(x,[db,pb],role);pj,cj=propagate(sj,601,1202);del sj
    pairs['joint']=(pj[:len(q)],pj[len(q):]);checks['joint_graph']=dict(graph=mj,solver=cj)
    for name,(a,b) in pairs.items():
        ap,pr,checks[name]=evaluate(a[sel],b,ql[sel],gl,split)
        saved[name+'_ap']=ap;saved[name+'_precision']=pr;reports[name]=data.summary(ap,pr,base)
        print(name,reports[name],flush=True)
    torch.save(saved,O/(split+'.pt'))
    out=dict(split=split,reports=reports,checks=checks,seconds=time.time()-start,gradients=False,training=False,novelty='low, adapted ZLaP')
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)