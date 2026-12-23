"""Independent fixed-seed pilot on one split per T4; no optimization or network."""
import json,sys,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
from data import BASE,CACHE,CK,load,evaluate,summary
from transforms import Views,MODES

def main(dataset):
    start=time.time();torch.set_num_threads(1);torch.manual_seed(42);np.random.seed(42)
    out=BASE/'contour-occupancy';out.mkdir(exist_ok=True)
    classes=json.loads((CACHE/'classes.json').read_text())[dataset]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    paths=[paths[i] for i in ix];ql=ql[ix];q=q[ix].cuda();g=g.cuda()
    assert all(Path(p).is_file() for p in paths), paths[:2]
    draw=torch.load(BASE/'drawing.pt',weights_only=True).float().cuda()
    photo=torch.load(BASE/'photo.pt',weights_only=True).float().cuda()
    gallery=(100*g@photo.T).softmax(1)
    baseline=evaluate((100*q@draw.T).softmax(2).mean(1),gallery,ql,gl,dataset)
    report={'dataset':dataset,'n_queries':len(ix),'n_gallery':len(g),'seed':42,
            'selection':'fixed random 768, diagnostic only','baseline':summary(*baseline),'methods':{}}
    model=torch.jit.load(CK,map_location='cuda').eval()
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
    rows={m:[] for m in MODES}
    loader=DataLoader(Views(paths),batch_size=64,num_workers=2,pin_memory=True)
    for batch in loader:
        for m in MODES:
            x=(batch[m].cuda(non_blocking=True).float()/255-mean)/std
            z=torch.stack((normalize(model.encode_image(x.half()).float()),normalize(model.encode_image(x.flip([-1]).half()).float())),dim=1)
            rows[m].append(z.cpu())
    evidence={'indices':ix,'labels':ql,'baseline_ap':baseline[0],'baseline_p':baseline[1]}
    for m in MODES:
        z=torch.cat(rows[m]).cuda()
        ap,pr=evaluate((100*z@draw.T).softmax(2).mean(1),gallery,ql,gl,dataset)
        report['methods'][m]=summary(ap,pr,baseline[0])
        evidence[m+'_ap']=ap;evidence[m+'_p']=pr;evidence[m+'_features']=z.cpu()
        if m=='native':report['native_feature_max_error']=(z-q).abs().max().item()
        print(m,report['methods'][m],flush=True)
    report['seconds']=time.time()-start
    dest=out/f'{dataset}.pt';torch.save(evidence,dest)
    report['evidence_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    (out/f'{dataset}.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

if __name__=='__main__':
    with torch.inference_mode():main(sys.argv[1])
