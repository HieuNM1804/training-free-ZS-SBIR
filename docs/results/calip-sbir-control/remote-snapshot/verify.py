"""Numerical replay against CALIP equations and stored retrieval evidence."""
import json,sys,hashlib,torch
from pathlib import Path
P=Path('/kaggle/working/clip-rank');O=P/'calip-sbir-control'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,CK
from dataset import Images
from readout import CalipReader

@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False);reader=CalipReader(m)
    classes=json.loads((P/'sketchy/classes.json').read_text())['sketchy_1'];paths,_,_=load('sketch',classes)
    x=torch.stack([Images(paths)[i] for i in range(3)]).cuda()
    t=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    got,identity=reader(x,t)
    features=torch.nn.functional.normalize(m.visual.ln_post(reader.tokens)@m.visual.proj,dim=-1)
    references=[]
    for f in features:
        global_feature=f[0:1];spatial=f[1:];a=2*spatial@t.T
        new_t=a.softmax(0).T@spatial
        new_v=a.softmax(1)@t
        pooled=new_v.mean(0)+new_v.max(0).values
        references.append(torch.stack(((100*global_feature@t.T).squeeze(0),(100*global_feature@new_t.T).squeeze(0),100*pooled@t.T)))
    error=(torch.stack(references)-got[:,:3]).abs().max().item()
    # Distinguish rounding from equation mismatch using both forms in FP64.
    f64=features.double();t64=t.double();p64=f64[:,1:];n64=f64[:,0]
    a64=2*(p64@t64.T)
    text64=a64.softmax(1).transpose(1,2)@p64
    visual64=a64.softmax(2)@t64
    pooled64=visual64.mean(1)+visual64.max(1).values
    batch64=torch.stack((100*n64@t64.T,100*(n64[:,None]*text64).sum(-1),100*pooled64@t64.T),1)
    loop64=[]
    for f in f64:
        native64=f[0:1];patch64=f[1:];a=2*patch64@t64.T
        new_t=a.softmax(0).T@patch64;new_v=a.softmax(1)@t64
        pooled=new_v.mean(0)+new_v.max(0).values
        loop64.append(torch.stack(((100*native64@t64.T).squeeze(0),(100*native64@new_t.T).squeeze(0),100*pooled@t64.T)))
    equation64_error=(batch64-torch.stack(loop64)).abs().max().item()
    assert equation64_error<1e-10,equation64_error
    torch.testing.assert_close(got[:,:3].double(),batch64,rtol=1e-5,atol=1e-5)
    rounding_error=(got[:,:3].double()-batch64).abs().max().item()
    separate=torch.cat([reader(v[None],t)[0] for v in x]);batch_error=(got-separate).abs().max().item();assert batch_error<1e-3,batch_error
    checks=[]
    for split in ('sketchy_1','sketchy_2'):
        meta=json.loads((O/(split+'.json')).read_text());f=O/(split+'.pt')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==meta['evidence_sha256']
        rows=torch.load(f,weights_only=True)
        assert rows['indices'].unique().numel()==768
        for name,result in meta['conditions'].items():
            ap,pr=rows[name+'_ap'],rows[name+'_p']
            assert torch.isfinite(ap).all() and torch.isfinite(pr).all()
            assert abs(100*ap.mean().item()-result['mAP'])<3e-5
            assert abs(100*pr.mean().item()-result['precision'])<3e-5
            assert abs((100*(ap-rows['baseline_ap'])).mean().item()-result['delta_mAP'])<3e-5
        checks.append({'split':split,'conditions':len(meta['conditions'])})
    reader.close()
    result={'all_checks_passed':True,'initial_fp32_absolute_gate_failed':error>1e-4,'official_equation_fp32_max_error':error,'official_equation_fp64_max_error':equation64_error,'fp32_vs_fp64_max_error':rounding_error,'fp32_reference_tolerance':{'rtol':1e-5,'atol':1e-5},'batch_logit_max_error':batch_error,'native_embedding_max_error':identity,'checks':checks,'scope':'equation replay and sampled batch invariance plus stored metrics, not novelty or transfer'}
    (O/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
