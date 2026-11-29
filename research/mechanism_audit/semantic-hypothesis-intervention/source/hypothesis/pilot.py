"""Prior-free visual checking of semantic hypotheses: exploratory pilot."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'semantic-hypothesis-intervention'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,evaluate,summary,CK
from dataset import Images
from reader import HypothesisReader

@torch.inference_mode()
def main(split):
    begin=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    qp,ql,q=load('sketch',classes);gp,pl,p=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    qp=[qp[i] for i in ix];ql=ql[ix];q=q[ix].cuda();p=p.cuda()
    drawing=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    bq=(100*q@drawing.T).softmax(2).mean(1);bp=(100*p@photo.T).softmax(1)
    baseline=evaluate(bq,bp,ql,pl,split)
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().eval();del ck
    m.requires_grad_(False)
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
    reader=HypothesisReader(m,((torch.ones(1,3,224,224,device='cuda')-mean)/std).half())
    errors=[]
    def encode(paths,text,flip):
        rows=[[],[]]
        for x in DataLoader(Images(paths),batch_size=32,num_workers=2,pin_memory=True):
            x=x.cuda().half();views=[[],[]]
            for v in ((x,x.flip([-1])) if flip else (x,)):
                a,b,_,error=reader.read(v,text);errors.append(error)
                views[0].append((100*a).softmax(1).cpu());views[1].append((100*b).softmax(1).cpu())
            for i in (0,1):rows[i].append(torch.stack(views[i]).mean(0))
        return [torch.cat(r).cuda() for r in rows]
    qf=encode(qp,drawing,True);print('query complete',flush=True)
    pf=encode(gp,photo,False);print('gallery complete',flush=True)
    report={'split':split,'baseline':summary(*baseline),'diagnostic_only':True,'identity_max_error':max(errors),'conditions':{}}
    evidence={'indices':ix,'baseline_ap':baseline[0],'baseline_p':baseline[1]}
    for i,name in enumerate(('null_subtracted','self_confirmation')):
        for side,gallery in (('query',bp),('both',pf[i])):
            ap,pr=evaluate(qf[i],gallery,ql,pl,split);key=name+'-'+side
            report['conditions'][key]=summary(ap,pr,baseline[0]);evidence[key+'_ap']=ap;evidence[key+'_p']=pr
    O.mkdir(exist_ok=True);dest=O/f'{split}.pt';torch.save(evidence,dest)
    report['seconds']=time.time()-begin;report['evidence_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    (O/f'{split}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True);reader.close()

if __name__=='__main__':main(sys.argv[1])
