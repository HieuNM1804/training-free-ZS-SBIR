from pathlib import Path
import sys,json,hashlib,gzip
import torch
from torch.nn.functional import normalize
from run import P,O,load,build_model,OfflineTokenizer,digest

@torch.inference_mode()
def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    manifest=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);tokens=OfflineTokenizer(P)(['','a photo of an object.'])
    roots=normalize(model.encode_text(tokens.cuda()).float(),dim=-1).cpu().double()
    after=digest(model);assert before==after;del model
    checks={};identities={}
    for split in ('sketchy_1','sketchy_2'):
        classes=json.loads((P/'sketchy/classes.json').read_text())[split]
        paths,ql,q=load('sketch',classes);photos,gl,g=load('photo',classes)
        x=torch.load(O/(split+'.pt'),weights_only=True)
        q=normalize(q,dim=-1).double();g=normalize(g,dim=-1).double()
        assert torch.equal(ql,gl[x['source']]) and torch.equal(ql,gl[x['within']])
        assert (ql!=gl[x['other']]).all() and (x['source']!=x['within']).all()
        for i,source in enumerate(x['source'].tolist()):
            assert Path(paths[i]).stem.rsplit('-',1)[0]==Path(photos[source]).stem
        errors={}
        for name,r in [('empty',roots[0]),('object',roots[1]),('zero',torch.zeros(512,dtype=torch.float64))]:
            for flip in (0,1):
                a=q[:,flip];values=[]
                for index in (x['source'],x['within'],x['other']):
                    b=g[index];ab=(a*b).sum(1);aa=(a*a).sum(1);bb=(b*b).sum(1);ar=(a*r).sum(1);br=(b*r).sum(1);rr=r.square().sum()
                    values.append((ab-aa-br+ar)/((aa+rr-2*ar)*(aa+bb-2*ab)).clamp_min(1e-20).sqrt())
                key=name+'-'+str(flip);error=float((torch.stack(values,1)-x[key]['entailment']).abs().max())
                assert error<2e-6,(split,key,error);errors[key]=error
        checks[split]=errors;identities[split]=dict(sketch_paths=paths,photo_paths=photos)
    with gzip.open(O/'pair-identities.json.gz','wt',encoding='utf-8') as f:json.dump(identities,f)
    out=dict(source_hashes_verified=True,source_pairing_verified=True,algebraic_formula_errors=checks,parameters_before=before,parameters_after=after,verification_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/'verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)

if __name__=='__main__':main()
