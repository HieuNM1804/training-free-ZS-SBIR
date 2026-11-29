"""Kaggle replay of fixed head selection and all retrieval conditions."""
from common import *
from verify_intervention import verify_intervention

@torch.inference_mode()
def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    for name in ('calibration-source-manifest.json','pilot-source-manifest.json'):
        manifest=json.loads((O/name).read_text())
        assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    selection=json.loads((O/'selection.json').read_text());changes={}
    for part in (0,1):changes.update(torch.load(O/('calibration-'+str(part)+'.pt'),weights_only=True)['changes'])
    scores={k:float((v[:64]-v[64:]).mean()) for k,v in changes.items()}
    order=sorted(scores,key=lambda k:(-scores[k],k))
    assert selection['selected']==[list(map(int,k.split('_'))) for k in order[:4]]
    assert scores==selection['scores'];result={}
    for split in ('sketchy_1','sketchy_2'):
        report=json.loads((O/(split+'.json')).read_text());path=O/(split+'.pt')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==report['evidence_sha256']
        assert hashlib.sha256((O/'selection.json').read_bytes()).hexdigest()==report['checks']['selection_sha256']
        rows=torch.load(path,weights_only=True,map_location='cpu')
        posts=torch.load(O/(split+'-posteriors.pt'),weights_only=True,map_location='cpu')
        classes=json.loads((P/'sketchy/classes.json').read_text())[split]
        _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
        ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
        assert torch.equal(ix,rows['indices']) and torch.equal(ql[ix],rows['labels'])
        u=torch.load(P/'photo.pt',weights_only=True).float().cuda();gp=(100*g.cuda()@u.T).softmax(-1)
        errors={}
        for name,post in posts.items():
            ap,pr=evaluate(post.cuda(),gp,ql[ix],gl,split)
            ae=(ap.cpu()-rows[name+'_ap']).abs().max().item();pe=(pr.cpu()-rows[name+'_p']).abs().max().item()
            assert ae==0 and pe==0;errors[name]=[ae,pe]
        result[split]=dict(replay_errors=errors)
    result['intervention_checks']=verify_intervention(selection)
    result.update(source_hashes_verified=True,head_selection_replayed=True,verify_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
