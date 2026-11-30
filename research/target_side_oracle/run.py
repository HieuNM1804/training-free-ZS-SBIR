from pathlib import Path
import hashlib,json,sys,time
import torch
from torch.nn.functional import one_hot
P=Path('/kaggle/working/clip-rank');O=P/'target-side-oracle-audit'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis'),str(P/'lexical-centroid-control')]
import data
from metrics import evaluate
from readout import bootstrap

def recognition(p,y,classes):
    pred=p.argmax(1).cpu();ranking=p.argsort(1,descending=True).cpu();k=len(classes)
    confusion=torch.bincount(y*k+pred,minlength=k*k).reshape(k,k)
    return {'top1':float((pred==y).float().mean()*100),
            'top2':float((ranking[:,:min(2,k)]==y[:,None]).any(1).float().mean()*100),
            'top5':float((ranking[:,:min(5,k)]==y[:,None]).any(1).float().mean()*100),
            'confusion':confusion.tolist(),'classes':classes,'counts':torch.bincount(y,minlength=k).tolist()}

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;start=time.time()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);gpaths,gl,g=data.load('photo',classes)
    full=torch.load(P/'target-vocabulary-full'/(split+'.pt'),weights_only=True)
    prior=json.loads((P/'target-vocabulary-full'/(split+'.json')).read_text())
    assert torch.equal(ql,full['query_labels']) and torch.equal(gl,full['gallery_labels'])
    for names,key in [(paths,'query_paths_sha256'),(gpaths,'gallery_paths_sha256')]:
        assert hashlib.sha256(json.dumps(names).encode()).hexdigest()==prior[key]
    bank=torch.load(P/'target-vocabulary-full'/(split+'-banks.pt'),weights_only=True)['closed']
    assert len(bank['drawing'])==len(classes)==len(bank['photo'])
    selected=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)['selected']
    qp=(100*q.cuda()@bank['drawing'].cuda().T).softmax(-1).mean(1)
    gp=(100*g.cuda()@bank['photo'].cuda().T).softmax(-1)
    recognition_report={'all_sketches':recognition(qp,ql,classes),'pilot_sketches':recognition(qp[selected],ql[selected],classes),'photos':recognition(gp,gl,classes)}
    qp=qp[selected];labels=ql[selected];qo=one_hot(labels,len(classes)).float().cuda();go=one_hot(gl,len(classes)).float().cuda()
    saved={'selected':selected,'query_labels':labels,'gallery_labels':gl,'query_posterior':qp.cpu(),'photo_posterior':gp.cpu()}
    report={};checks={};base=None
    for name,a,b in [('baseline',qp,gp),('query_oracle',qo,gp),('gallery_oracle',qp,go),('both_oracle',qo,go)]:
        primary=None if name=='baseline' else a@b.T
        ap,precision,check=evaluate(qp,gp,labels,gl,split,primary)
        if base is None:base=ap
        if name=='both_oracle':assert torch.equal(ap,torch.ones_like(ap)) and torch.equal(precision,torch.ones_like(precision))
        saved[name+'_ap']=ap;saved[name+'_precision']=precision;checks[name]=check
        correct=qp.argmax(1).cpu()==labels
        groups={}
        for group,mask in [('query_top1_correct',correct),('query_top1_incorrect',~correct)]:
            groups[group]={'count':int(mask.sum()),'mAP':float(ap[mask].mean()*100),'delta_mAP':float((ap-base)[mask].mean()*100)}
        report[name]={**data.summary(ap,precision,base),**bootstrap(ap,base,labels),'subsets':groups}
        print(split,name,json.dumps(report[name]),flush=True)
    reference=full['closed_ap'][selected];error=float((base-reference).abs().max())
    checks['baseline']['old_full_ap_max_error']=error
    checks['baseline']['old_full_mean_delta_points']=float((base-reference).mean()*100)
    assert error<2e-6,('native closed baseline replay',error)
    torch.save(saved,O/(split+'.pt'))
    result={'split':split,'reports':report,'checks':checks,'recognition':recognition_report,
            'query_paths':[paths[i] for i in selected.tolist()],'query_paths_sha256':prior['query_paths_sha256'],
            'gallery_paths_sha256':prior['gallery_paths_sha256'],'instance_labels_used_in_oracle_ranking':True,
            'method':False,'training':False,'gradients':False,'seconds':time.time()-start}
    (O/(split+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False));print('DONE',split,flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
