"""Frozen-network interventional response diagnosis, without fitted parameters."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'causal-response-identification'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,evaluate,summary,CK
from torch.nn.functional import normalize
from dataset import Images
from encoder import CausalEncoder
from measurement import diagnose

@torch.inference_mode()
def main(split):
    begin=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    qp,ql,q=load('sketch',classes);gp,pl,p=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    qp=[qp[i] for i in ix];ql=ql[ix];q=q[ix].cuda();p=p.cuda()
    drawing=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    semantic=(100*q@drawing.T).softmax(2).mean(1)@(100*p@photo.T).softmax(1).T
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().eval();del ck
    m.requires_grad_(False);reader=CausalEncoder(m)
    first=Images(qp)[0][None].cuda().half();check=reader.verify(first)
    assert check<0.003,check
    def encode(paths,flip):
        rows=[]
        for x in DataLoader(Images(paths),batch_size=64,num_workers=2,pin_memory=True):
            x=x.cuda().half();z=reader(x)
            if flip:z=(z+reader(x.flip([-1])))/2
            rows.append(z.cpu())
        return torch.cat(rows).cuda()
    qf=encode(qp,True);print('query complete',flush=True)
    pf=encode(gp,False);print('gallery complete',flush=True)
    report,rows=diagnose(qf,pf,ql,pl,semantic)
    baseline=evaluate((100*q@drawing.T).softmax(2).mean(1),(100*p@photo.T).softmax(1),ql,pl,split)
    report['baseline']=summary(*baseline);report['retrieval_controls']={}
    dq=qf[:,1:]-qf[:,:1];dp=pf[:,1:]-pf[:,:1]
    descriptors={'native':(qf[:,0],pf[:,0]),'raw':(dq,dp),
                 'mean_response':(dq.mean(1),dp.mean(1)),
                 'centered_response':(dq-dq.mean(1,keepdim=True),dp-dp.mean(1,keepdim=True))}
    for name,(a,b) in descriptors.items():
        ap,precision=evaluate(normalize(a.flatten(1),dim=1),normalize(b.flatten(1),dim=1),ql,pl,split)
        report['retrieval_controls'][name]=summary(ap,precision,baseline[0])
        rows[name+'_ap']=ap;rows[name+'_precision']=precision
        print('retrieval',name,report['retrieval_controls'][name],flush=True)
    report.update(split=split,seed=42,queries=len(q),gallery=len(p),cached_tail_max_error=check,
                  diagnostic_only=True,grouping='eight seeded random neuron partitions, block 9')
    O.mkdir(exist_ok=True);rows.update(indices=ix,labels=ql,baseline_ap=baseline[0],baseline_precision=baseline[1])
    torch.save({'query':qf.cpu(),'gallery':pf.cpu(),'indices':ix},O/f'{split}-features.pt')
    dest=O/f'{split}.pt';torch.save(rows,dest)
    report['seconds']=time.time()-begin;report['evidence_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    (O/f'{split}.json').write_text(json.dumps(report,indent=2));reader.close();print(json.dumps(report),flush=True)

if __name__=='__main__':main(sys.argv[1])
