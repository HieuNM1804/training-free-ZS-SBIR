"""Fixed readout pilot with canonical per-query evidence."""
from encode import *
from data import load,evaluate,summary

@torch.inference_mode()
def main(split):
    banks,checks=encode_banks();begin=time.time()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    q=q[ix].cuda();ql=ql[ix];g=g.cuda()
    t=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    u=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    def score(a,b):return evaluate((100*q@a.cuda().T).softmax(-1).mean(1),(100*g@b.cuda().T).softmax(-1),ql,gl,split)
    base=score(t,u);rows=dict(indices=ix,labels=ql,baseline_ap=base[0].cpu(),baseline_p=base[1].cpu())
    report=dict(split=split,queries=len(ix),gallery=len(g),baseline=summary(*base),conditions={},checks=checks,no_gradients_or_training=True,novelty='low; raw noun-to-EOS contribution diagnostic')
    for name in ('native','noun','all_source'):
        ap,pr=score(banks['drawing'][name],banks['photo'][name])
        rows[name+'_ap']=ap.cpu();rows[name+'_p']=pr.cpu()
        report['conditions'][name]=summary(ap,pr,base[0]);print(name,report['conditions'][name],flush=True)
    torch.save(rows,O/(split+'.pt'));torch.save(banks,O/(split+'-banks.pt'))
    report['evidence_sha256']=hashlib.sha256((O/(split+'.pt')).read_bytes()).hexdigest()
    report['seconds_evaluation']=time.time()-begin
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))

if __name__=='__main__':main(sys.argv[1])
