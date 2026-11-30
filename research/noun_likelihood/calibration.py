from pathlib import Path
import sys,json,time
import torch
P=Path('/kaggle/working/clip-rank');O=P/'generative-noun-likelihood'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from metrics import evaluate

@torch.inference_mode()
def main(split):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;start=time.time()
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    old=torch.load(P/'generative-semantic-diagnosis'/(split+'.pt'),weights_only=True);sel=old['selected']
    record=json.loads((O/(split+'-scores.json')).read_text())
    assert record['paths']==[paths[i] for i in sel.tolist()]
    raw=torch.load(O/(split+'-scores.pt'),weights_only=True)['log_scores'].cuda()
    blank=torch.load(O/'blank-scores.pt',weights_only=True)
    sequences=torch.load(O/(split+'-scores.pt'),weights_only=True)['sequences']
    assert blank['sequences']==sequences
    calibrated=(raw-blank['log_scores'].cuda()).softmax(-1)
    posterior=raw.softmax(-1);assert float((posterior.sum(1)-1).abs().max())<2e-6
    db=torch.load(P/'drawing.pt',weights_only=True).cuda();pb=torch.load(P/'photo.pt',weights_only=True).cuda()
    qp=(100*q.cuda()@db.T).softmax(-1).mean(1)[sel];gp=(100*g.cuda()@pb.T).softmax(-1)
    caption=(100*old['caption_features'][:-1].cuda()@pb.T).softmax(-1)
    visual=torch.nn.functional.normalize(posterior@pb,dim=1)
    perm=torch.randperm(len(sel),generator=torch.Generator().manual_seed(137))
    pairs=dict(baseline=(qp,gp),caption=(caption,gp),noun=(posterior,gp),noun_visual=(visual,g.cuda()),shuffled=(posterior[perm],gp),calibrated=(calibrated,gp),calibrated_visual=(torch.nn.functional.normalize(calibrated@pb,dim=1),g.cuda()))
    saved=dict(selected=sel,query_labels=ql[sel],gallery_labels=gl,posterior=posterior.cpu());reports={};checks={};base=None
    for name,(a,b) in pairs.items():
        ap,pr,checks[name]=evaluate(a,b,ql[sel],gl,split)
        if base is None:base=ap
        saved[name+'_ap']=ap;saved[name+'_precision']=pr;reports[name]=data.summary(ap,pr,base)
        print(name,reports[name],flush=True)
    for name,key in [('baseline','baseline'),('caption','caption_semantic')]:
        error=float((saved[name+'_ap']-old[key+'_ap']).abs().max());assert error<2e-6,error
        checks[name+'_replay']=error
    previous=torch.load(O/(split+'.pt'),weights_only=True)
    checks['noun_replay']=float((saved['noun_ap']-previous['noun_ap']).abs().max());assert checks['noun_replay']<2e-6
    saved['calibrated_posterior']=calibrated.cpu()
    torch.save(saved,O/('calibration-'+split+'.pt'))
    (O/('calibration-'+split+'.json')).write_text(json.dumps(dict(split=split,reports=reports,checks=checks,seconds=time.time()-start,gradients=False,training=False,novelty='low, generative sequence likelihood'),indent=2))
    print('DONE',split,flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
