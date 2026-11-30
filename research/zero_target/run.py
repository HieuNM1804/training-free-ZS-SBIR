from pathlib import Path
import hashlib,json,sys,time
import torch
from torch.nn.functional import normalize,one_hot
P=Path('/kaggle/working/clip-rank');O=P/'zero-target-control'
sys.path[:0]=[str(O),str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'finch-group-diagnosis'),str(P/'lexical-centroid-control')]
import data
from native_clip import build_model
from views import Views
from voting import Voter,fixture
from metrics import evaluate
from readout import bootstrap

def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;start=time.time()
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);gpaths,gl,g=data.load('photo',classes)
    full=torch.load(P/'target-vocabulary-full'/(split+'.pt'),weights_only=True)
    meta=json.loads((P/'target-vocabulary-full'/(split+'.json')).read_text())
    assert torch.equal(ql,full['query_labels']) and torch.equal(gl,full['gallery_labels'])
    assert hashlib.sha256(json.dumps(paths).encode()).hexdigest()==meta['query_paths_sha256']
    assert hashlib.sha256(json.dumps(gpaths).encode()).hexdigest()==meta['gallery_paths_sha256']
    sel=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)['selected'][:256]
    bank=torch.load(P/'target-vocabulary-full'/(split+'-banks.pt'),weights_only=True)['closed']
    db=bank['drawing'].cuda();pb=bank['photo'].cuda()
    baseline=(100*q.cuda()@db.T).softmax(-1).mean(1)[sel];gp=(100*g.cuda()@pb.T).softmax(-1)
    chosen=[paths[i] for i in sel.tolist()];dataset=Views(chosen);checks={'augmentation':dataset.fixture(),'voting_fixture':fixture()}
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);assert before==meta['parameter_hash_before']
    voter=Voter(db);features=[];outputs=[];diagnostics=[];crops=[]
    raw_path=O/(split+'-features.pt');reuse=raw_path.exists()
    if reuse:
        cached=torch.load(raw_path,weights_only=True);assert torch.equal(cached['selected'],sel)
        checks['reused_feature_sha256']=hashlib.sha256(raw_path.read_bytes()).hexdigest()
        loader=[(None,coordinates[None]) for coordinates in cached['crops']]
    else:loader=torch.utils.data.DataLoader(dataset,batch_size=1,num_workers=4)
    for index,(images,coordinates) in enumerate(loader):
        f=cached['features'][index].cuda() if reuse else normalize(model.encode_image(images[0].cuda()).float(),dim=-1)
        out,diag=voter(f);p=((f@db.T)/.01).softmax(-1)
        areas=coordinates[0,:,2]*coordinates[0,:,3]
        largest=areas.argsort(descending=True,stable=True)[:19]
        random=torch.randperm(64,generator=torch.Generator().manual_seed(137+index))[:19]
        out['largest_mean']=p[largest.cuda()].mean(0);out['random_mean']=p[random.cuda()].mean(0)
        out['zero_hard']=one_hot(out['zero'].argmax(),len(classes)).float()
        diag['largest']=largest;diag['random']=random
        outputs.append({k:v.cpu() for k,v in out.items() if k!='remaining_mean'})
        features.append(f.cpu());diagnostics.append(diag);crops.append(coordinates[0])
        if index==0:
            if reuse:
                pixels,coords=dataset[0];assert torch.equal(coords,coordinates[0])
                images=pixels[None]
                replay=normalize(model.encode_image(pixels.cuda()).float(),dim=-1)
                error=float((f-replay).abs().max());assert error<2e-6
                checks['cached_first_query_64view_feature_error']=error
            separate=normalize(model.encode_image(images[0,:1].cuda()).float(),dim=-1)
            error=float((f[:1]-separate).abs().max());assert error<2e-6;checks['standard_batch_error']=error
        if index%32==0:print(split,'encoded',index,'seconds',round(time.time()-start,1),flush=True)
    after=digest(model);assert before==after and all(not p.requires_grad and p.grad is None for p in model.parameters());del model
    outputs={k:torch.stack([v[k] for v in outputs]) for k in outputs[0]}
    if not reuse:torch.save({'features':torch.stack(features),'crops':torch.stack(crops),'diagnostics':diagnostics,'selected':sel},raw_path)
    conditions={'baseline':baseline,'baseline_hard':one_hot(baseline.argmax(1),len(classes)).float(),**{k:v.cuda() for k,v in outputs.items()}}
    reports={};saved={'selected':sel,'query_labels':ql[sel],'gallery_labels':gl,'outputs':{k:v.cpu() for k,v in conditions.items()},'fallback_events':voter.events};base=None
    baseline_correct=baseline.argmax(1).cpu()==ql[sel]
    for name,probability in conditions.items():
        assert torch.isfinite(probability).all() and float((probability.sum(1)-1).abs().max())<2e-6
        ap,precision,checks[name]=evaluate(probability,gp,ql[sel],gl,split)
        if base is None:
            base=ap;error=float((ap-full['closed_ap'][sel]).abs().max());assert error<2e-6
            checks[name]['old_full_ap_error']=error
        correct=probability.argmax(1).cpu()==ql[sel]
        reports[name]={**data.summary(ap,precision,base),**bootstrap(ap,base,ql[sel]),
                       'top1_accuracy':float(correct.float().mean()*100),'class_repaired':int((correct&~baseline_correct).sum()),'class_harmed':int((~correct&baseline_correct).sum())}
        saved[name+'_ap']=ap;saved[name+'_precision']=precision
        print(split,name,json.dumps(reports[name]),flush=True)
    comparisons={name:{**bootstrap(saved['zero_ap'],saved[name+'_ap'],ql[sel]),'delta_mAP':float((saved['zero_ap']-saved[name+'_ap']).mean()*100)} for name in ['standard','mean64','selected_mean','largest_mean','random_mean']}
    torch.save(saved,O/(split+'.pt'))
    report={'split':split,'reports':reports,'checks':checks,'comparisons':comparisons,'selected_paths':chosen,
            'parameter_hash_before':before,'parameter_hash_after':after,'fallback_events':voter.events,
            'tied_queries':sum(d['event']['tied'] for d in diagnostics),'classes':classes,
            'feature_sha256':hashlib.sha256((O/(split+'-features.pt')).read_bytes()).hexdigest(),
            'training':False,'gradients':False,'construction_uses_instance_labels':False,'novelty':'low; ZERO with authorized target-name pool','seconds':time.time()-start}
    (O/(split+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False));print('DONE',split,flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
