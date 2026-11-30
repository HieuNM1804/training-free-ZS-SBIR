from pathlib import Path
import sys,json,time
import torch
P=Path('/kaggle/working/clip-rank');O=P/'lexical-centroid-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from metrics import evaluate
from readout import centroids,verify,bootstrap

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;start=time.time()
    while not all((O/(kind+'-encode.json')).exists() for kind in ['name','gloss']):
        assert time.time()-start<900,'text encoding did not finish'
        time.sleep(3)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    old=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
    sel=old['selected'][:256];assert torch.equal(ql[sel],old['query_labels'][:256])
    db=torch.load(P/'drawing.pt',weights_only=True).cuda();pb=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp=(100*q.cuda()@db.T).softmax(-1).mean(1)[sel]
    gp=(100*g.cuda()@pb.T).softmax(-1)
    ap,pr,check=evaluate(qp,gp,ql[sel],gl,split)
    assert torch.equal(ap,old['baseline_ap'][:256])
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl,native_ap=ap,native_precision=pr)
    reports=dict(native=data.summary(ap,pr,ap));checks=dict(native=check)
    base=ap;raw={};q=q[sel].cuda();g=g.cuda()
    for kind in ['name','gloss']:
        bank=torch.load(O/(kind+'-bank.pt'),weights_only=True)['bank'].cuda()
        cq,qi=centroids(q.flatten(0,1),bank);cg,gi=centroids(g,bank)
        checks[kind+'_query']=verify(q.flatten(0,1),bank,cq,qi)
        checks[kind+'_gallery']=verify(g,bank,cg,gi)
        cq=cq.reshape(len(q),2,-1)
        raw[kind]=dict(query=cq.cpu(),gallery=cg.cpu(),query_indices=qi,gallery_indices=gi)
        del bank
        choices={'direct':(cq.mean(1),cg),'semantic':((100*cq@db.T).softmax(-1).mean(1),(100*cg@pb.T).softmax(-1))}
        for label,(qq,gg) in choices.items():
            name=kind+'_'+label;ap,pr,checks[name]=evaluate(qq,gg,ql[sel],gl,split)
            saved[name+'_ap']=ap;saved[name+'_precision']=pr
            reports[name]=dict(**data.summary(ap,pr,base),**bootstrap(ap,base,ql[sel]));print(split,name,reports[name],flush=True)
    torch.save(saved,O/(split+'.pt'));torch.save(raw,O/(split+'-centroids.pt'))
    report=dict(split=split,reports=reports,checks=checks,seconds=time.time()-start,selected_paths=[paths[i] for i in sel.tolist()],novelty='low; partial prior-art diagnostic',gradients=False,training=False)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
