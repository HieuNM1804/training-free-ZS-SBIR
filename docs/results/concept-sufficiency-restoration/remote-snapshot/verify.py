"""Kaggle checks for restoration identities and the stored retrieval results."""
import json,sys,hashlib,torch
from pathlib import Path
P=Path('/kaggle/working/clip-rank');O=P/'concept-sufficiency-restoration'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,CK
from dataset import Images
from restoration import Restoration
from checks import verify_reader

@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False)
    t=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    u=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    reader=Restoration(m,t,u)
    classes=json.loads((P/'sketchy/classes.json').read_text())['sketchy_1']
    paths,_,_=load('sketch',classes);dataset=Images(paths)
    x=torch.stack([dataset[i] for i in range(3)]).cuda()
    checks=verify_reader(reader,x,t);reader.close();records=[]
    for split in ('sketchy_1','sketchy_2'):
        a=json.loads((O/(split+'.json')).read_text());f=O/(split+'.pt')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==a['evidence_sha256']
        rows=torch.load(f,weights_only=True)
        assert rows['indices'].unique().numel()==768
        for name,result in a['conditions'].items():
            ap,pr=rows[name+'_ap'],rows[name+'_p']
            assert torch.isfinite(ap).all() and torch.isfinite(pr).all()
            assert ((ap>=0)&(ap<=1.00001)).all()
            assert abs(100*ap.mean().item()-result['mAP'])<3e-5
            assert abs(100*pr.mean().item()-result['precision'])<3e-5
            assert abs((100*(ap-rows['baseline_ap'])).mean().item()-result['delta_mAP'])<3e-5
        records.append({'split':split,'conditions':len(a['conditions']),'no_gradients_or_training':a['no_gradients_or_training']})
    out={'all_checks_passed':True,'operation_checks':checks,'metric_checks':records,'scope':'sampled identity and batch checks, stored metrics and checksums; not proof of causal identification or novelty'}
    (O/'verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)

if __name__=='__main__':main()
