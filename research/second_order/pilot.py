"""Prior-art second-order readout compared with canonical Semantic Dot."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'second-order-cross-domain'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,evaluate,summary,CK
from dataset import Images
from lens import SecondOrderLens

@torch.inference_mode()
def main(split):
    begin=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    qp,ql,q=load('sketch',classes);gp,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    qp=[qp[i] for i in ix];ql=ql[ix];q=q[ix].cuda();g=g.cuda()
    draw=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    photo=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().eval();del ck
    m.requires_grad_(False);lens=SecondOrderLens(m)
    def encode(paths,flipped):
        rows={k:[] for k in ('native','8','9','10','sum')}
        for x in DataLoader(Images(paths),batch_size=64,num_workers=2,pin_memory=True):
            x=x.cuda().half();views={k:[] for k in rows}
            for v in ((x,x.flip([-1])) if flipped else (x,)):
                native=normalize(m.encode_image(v).float(),dim=1)
                views['native'].append(native.cpu())
                for k,z in lens.features.items():views[k].append(normalize(z,dim=1).cpu())
            for k in rows:rows[k].append(torch.stack(views[k],dim=1))
        return {k:torch.cat(v).cuda() for k,v in rows.items()}
    qf=encode(qp,True);print('query encoding complete',flush=True)
    gf=encode(gp,False);print('gallery encoding complete',flush=True)
    def score(a,b):return evaluate((100*a@draw.T).softmax(2).mean(1),(100*b@photo.T).softmax(1),ql,gl,split)
    base=score(q,g);evidence={'indices':ix,'baseline_ap':base[0],'baseline_p':base[1]}
    report={'split':split,'queries':len(ix),'gallery':len(g),'baseline':summary(*base),'prior_art_diagnostic':True,'conditions':{}}
    for k in qf:
        for side in ('query','both'):
            ap,pr=score(qf[k],g if side=='query' else gf[k][:,0]);name=side+'-'+k
            report['conditions'][name]=summary(ap,pr,base[0]);evidence[name+'_ap']=ap;evidence[name+'_p']=pr
            print(name,report['conditions'][name],flush=True)
    O.mkdir(exist_ok=True);dest=O/f'{split}.pt';torch.save(evidence,dest)
    report['seconds']=time.time()-begin;report['evidence_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    (O/f'{split}.json').write_text(json.dumps(report,indent=2));lens.close()

if __name__=='__main__':main(sys.argv[1])
