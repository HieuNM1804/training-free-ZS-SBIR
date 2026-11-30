"""Kaggle replay and independent AP formula for two completed controls."""
from pathlib import Path
import sys,json,hashlib,zipfile,time
import torch
P=Path('/kaggle/working/clip-rank')
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load

def check_scores(q,g,ql,gl,split,saved,prefix):
    ap=[];pr=[];cut=200 if split=='sketchy_2' else len(g);pk=200 if split=='sketchy_2' else 100
    gl=gl.cuda();ql=ql.cuda()
    for lo in range(0,len(q),128):
        ranks=(q[lo:lo+128]@g.T).argsort(dim=1,descending=True)[:,:cut]
        hit=(gl[ranks]==ql[lo:lo+128,None]).float()
        v=hit.cumsum(1)/torch.arange(1,cut+1,device='cuda')
        ap.append(((v*hit).sum(1)/hit.sum(1).clamp_min(1)).cpu());pr.append(hit[:,:pk].mean(1).cpu())
    ap=torch.cat(ap);pr=torch.cat(pr)
    ae=float((ap-saved[prefix+'_ap']).abs().max());pe=float((pr-saved[prefix+'_precision']).abs().max())
    assert ae<2e-6 and pe<2e-6,(prefix,ae,pe)
    return dict(ap_max_error=ae,precision_max_error=pe)

@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    for family in ('target-mediated-context','lame-cross-domain-control'):
        root=P/family;verification={}
        manifest=json.loads((root/'source-manifest.json').read_text())
        assert all(hashlib.sha256((root/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
        for split in ('sketchy_1','sketchy_2'):
            report=json.loads((root/(split+'.json')).read_text());saved=torch.load(root/(split+'.pt'),weights_only=True)
            assert report['source_sha256']==manifest['pilot.py']
            classes=json.loads((P/'sketchy/classes.json').read_text())[split]
            paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes);q=q.cuda();g=g.cuda()
            selected=saved['selected'];checks={}
            if family=='target-mediated-context':
                assert report['selected_paths']==[paths[i] for i in selected.tolist()]
                for name,bank in saved['banks'].items():
                    qp=(100*q[selected]@bank['drawing'].cuda().T).softmax(-1).mean(1)
                    gp=(100*g@bank['photo'].cuda().T).softmax(-1)
                    checks[name]=check_scores(qp,gp,ql[selected],gl,split,saved,name)
                # Recomputable text banks remain remote; preserve compact per-query evidence locally.
                compact={k:v for k,v in saved.items() if k!='banks'}
            else:
                sys.path.insert(0,str(root));from inference import matrix,solve
                d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
                qp=(100*q@d.T).softmax(-1).mean(1);gp=(100*g@p.T).softmax(-1)
                nq=len(qp);n=nq+len(gp);probs=torch.cat((qp,gp));e={k:v.cuda() for k,v in saved['edges'].items()}
                within=matrix(torch.cat((e['qr'],e['gr']+nq)),torch.cat((e['qc'],e['gc']+nq)),n)
                cross=matrix(torch.cat((e['qgr'],e['gqr']+nq)),torch.cat((e['qgc']+nq,e['gqc'])),n)
                rng=torch.Generator(device='cuda').manual_seed(137)
                rc=e['qgc'][torch.randperm(len(e['qgc']),generator=rng,device='cuda')]
                sc=e['gqc'][torch.randperm(len(e['gqc']),generator=rng,device='cuda')]
                null=matrix(torch.cat((e['qgr'],e['gqr']+nq)),torch.cat((rc+nq,sc)),n)
                for name,w in [('baseline',None),('separate',within),('joint',((within+cross)*.5).coalesce()),('permuted_cross',((within+null)*.5).coalesce()),('half_within',(within*.5).coalesce())]:
                    y=probs if w is None else solve(probs,w)[0]
                    checks[name]=check_scores(y[:nq][selected],y[nq:],ql[selected],gl,split,saved,name)
                compact={k:v for k,v in saved.items() if k!='edges'}
            torch.save(compact,root/(split+'-compact.pt'))
            verification[split]=checks
        verification['source_hashes_verified']=True
        (root/'verification.json').write_text(json.dumps(verification,indent=2));print(family,json.dumps(verification),flush=True)
        with zipfile.ZipFile(root/'compact-evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
            for f in root.iterdir():
                if f.is_file() and (f.suffix in ('.py','.json','.log') or f.name.endswith('-compact.pt')):z.write(f,f.name)
        raw=(root/'compact-evidence.zip').read_bytes()
        meta=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),chunks=(len(raw)+119999)//120000)
        (root/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',family,json.dumps(meta),flush=True)

if __name__=='__main__':main()
