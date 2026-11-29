"""Full paired factorial attribution of a fixed, low-novelty prior-art control."""
import json,sys,time,hashlib
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');W=P/'waffle-sbir-prior-art';O=P/'waffle-error-attribution'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load,evaluate,summary
from analysis import analyze

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(1)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    old=torch.load(W/(split+'-full.pt'),weights_only=True)
    meta=json.loads((W/(split+'-full.json')).read_text())
    assert hashlib.sha256((W/(split+'-full.pt')).read_bytes()).hexdigest()==meta['evidence_sha256']
    assert torch.equal(old['labels'],ql) and torch.equal(old['indices'],torch.arange(len(q)))
    q=q.cuda();g=g.cuda()
    na=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    nb=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    wa=torch.load(W/'drawing.pt',weights_only=True)['words'].cuda()
    wb=torch.load(W/'photo.pt',weights_only=True)['words'].cuda()
    q0=(100*q@na.T).softmax(2).mean(1);q1=(100*q@wa.T).softmax(2).mean(1)
    g0=(100*g@nb.T).softmax(1);g1=(100*g@wb.T).softmax(1)
    rows={'labels':ql,'indices':old['indices'],'native_ap':old['baseline_ap'],'native_p':old['baseline_p'],'both_ap':old['words_ap'],'both_p':old['words_p']}
    conditions={}
    for name,a,b in [('query',q1,g0),('gallery',q0,g1)]:
        ap,pr=evaluate(a,b,ql,gl,split)
        rows[name+'_ap']=ap;rows[name+'_p']=pr
        conditions[name]=summary(ap,pr,rows['native_ap']);print(name,conditions[name],flush=True)
    rows['query_name_changed']=(q0.argmax(1)!=q1.argmax(1)).cpu()
    entropy=lambda x:-(x*x.clamp_min(1e-30).log()).sum(1)
    rows['query_entropy_change']=(entropy(q1)-entropy(q0)).cpu()
    report=analyze(rows);report.update(split=split,queries=len(q),gallery=len(g),conditions=conditions,baseline=meta['baseline'],both=meta['conditions']['words'],novelty='diagnostic of prior art; not a new method')
    O.mkdir(exist_ok=True);f=O/(split+'.pt');torch.save(rows,f)
    report['seconds']=time.time()-start;report['evidence_sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main(sys.argv[1])
