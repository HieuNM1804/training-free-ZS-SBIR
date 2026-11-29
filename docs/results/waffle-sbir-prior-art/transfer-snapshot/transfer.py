"""Locked, no-gradient TU-Berlin transfer of the low-novelty word control."""
import json,sys,time,hashlib
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'waffle-sbir-prior-art'
sys.path.insert(0,str(P/'contour-occupancy'))
import data

@torch.inference_mode()
def main():
    start=time.time();torch.set_num_threads(1)
    freeze=json.loads((O/'transfer-freeze.json').read_text())
    assert freeze['configuration']=='words' and freeze['no_gradients']
    for role,digest in freeze['banks'].items():
        assert hashlib.sha256((O/(role+'.pt')).read_bytes()).hexdigest()==digest
    data.CACHE=P
    classes=json.loads((P/'classes.json').read_text())['tuberlin'];assert len(classes)==30
    _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    assert len(q)==2130 and len(g)==27262,(len(q),len(g))
    q=q.cuda();g=g.cuda()
    def score(a,b):
        return data.evaluate((100*q@a.cuda().T).softmax(2).mean(1),(100*g@b.cuda().T).softmax(1),ql,gl,'tuberlin')
    baseline=score(torch.load(P/'drawing.pt',weights_only=True).float(),torch.load(P/'photo.pt',weights_only=True).float())
    a=torch.load(O/'drawing.pt',weights_only=True)['words']
    b=torch.load(O/'photo.pt',weights_only=True)['words']
    ap,pr=score(a,b)
    evidence={'labels':ql,'indices':torch.arange(len(q)),'baseline_ap':baseline[0],'baseline_p':baseline[1],'words_ap':ap,'words_p':pr}
    target=O/'tuberlin-full.pt';torch.save(evidence,target)
    report={'split':'tuberlin','classes':30,'queries':len(q),'gallery':len(g),'baseline':data.summary(*baseline),'conditions':{'words':data.summary(ap,pr,baseline[0])},'novelty':'low; prior-art adaptation requiring development','seconds':time.time()-start,'evidence_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'freeze':freeze}
    (O/'tuberlin-full.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main()
