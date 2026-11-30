from pathlib import Path
import hashlib,json,sys,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'cls-complete-cut-audit'
sys.path[:0]=[str(O),str(P/'contour-occupancy'),str(P/'residual-evidence-audit'),str(P/'register-mechanism-audit'),str(P/'finch-group-diagnosis'),str(P/'lexical-centroid-control')]
import data
from native_clip import build_model
from dataset import Images
from metrics import evaluate
from readout import bootstrap
from intervention import Intervention,fixture

def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);start=time.time()
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    qpaths,ql,q=data.load('sketch',classes);gpaths,gl,g=data.load('photo',classes)
    sel=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)['selected'][:256]
    photo_sel=torch.randperm(len(g),generator=torch.Generator().manual_seed(137))[:256]
    bank=torch.load(P/'target-vocabulary-full'/(split+'-banks.pt'),weights_only=True)['closed']
    db=bank['drawing'].cuda();pb=bank['photo'].cuda()
    base=(100*q.cuda()@db.T).softmax(-1).mean(1)[sel];gp=(100*g.cuda()@pb.T).softmax(-1)
    old=torch.load(P/'target-vocabulary-full'/(split+'.pt'),weights_only=True)
    meta=json.loads((P/'target-vocabulary-full'/(split+'.json')).read_text())
    assert torch.equal(ql,old['query_labels']) and torch.equal(gl,old['gallery_labels'])
    assert hashlib.sha256(json.dumps(qpaths).encode()).hexdigest()==meta['query_paths_sha256']
    assert hashlib.sha256(json.dumps(gpaths).encode()).hexdigest()==meta['gallery_paths_sha256']
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);assert before==meta['parameter_hash_before']
    intervention=Intervention(model);modes=['native','value_cut','cls_cut','self_cut']
    evidence={};checks={'formula_fixture':fixture()};mass={}
    for role,paths,indices,cache in [('sketch',qpaths,sel,q[sel]),('photo',gpaths,photo_sel,g[photo_sel])]:
        selected_paths=[paths[i] for i in indices.tolist()];outputs={m:[] for m in modes};intervention.stats={}
        for step,pixels in enumerate(torch.utils.data.DataLoader(Images(selected_paths),batch_size=32,num_workers=2,pin_memory=True)):
            pixels=pixels.cuda(non_blocking=True);views=[pixels,pixels.flip(-1)] if role=='sketch' else [pixels]
            for mode in modes:
                intervention.mode=mode
                result=torch.stack([normalize(model.encode_image(v).float(),dim=-1) for v in views],dim=1)
                outputs[mode].append(result.cpu())
            if step==0:
                intervention.mode='terminal';terminal=normalize(model.encode_image(pixels).float(),dim=-1)
                terminal_error=float((terminal-outputs['native'][-1][:,0].cuda()).abs().max());assert terminal_error==0
                checks[role+'_terminal_error']=terminal_error
                intervention.mode='cls_cut';single=normalize(model.encode_image(pixels[:1]).float(),dim=-1)
                batch_error=float((single-outputs['cls_cut'][-1][:1,0].cuda()).abs().max());assert batch_error<2e-6
                checks[role+'_batch_error']=batch_error
        for mode in modes:evidence[role+'_'+mode]=torch.cat(outputs[mode])
        native=evidence[role+'_native'];cache=cache if role=='sketch' else cache[:,None]
        error=float((native-cache).abs().max());assert error<2e-6;checks[role+'_native_feature_error']=error
        mass[role]={str(layer):torch.stack(rows).mean(0).tolist() for layer,rows in intervention.stats.items()}
        print(split,role,'encoded',round(time.time()-start,1),flush=True)
    intervention.close();after=digest(model);assert before==after and all(not p.requires_grad and p.grad is None for p in model.parameters());del model
    reports={};saved={'selected':sel,'photo_selected':photo_sel,'query_labels':ql[sel],'photo_labels':gl[photo_sel],'gallery_labels':gl,'features':evidence};native_ap=None
    for mode in ['cached']+modes:
        qp=base if mode=='cached' else (100*evidence['sketch_'+mode].cuda()@db.T).softmax(-1).mean(1)
        ap,precision,checks[mode]=evaluate(qp,gp,ql[sel],gl,split)
        if mode=='cached':
            cached_ap=ap;error=float((ap-old['closed_ap'][sel]).abs().max());assert error<2e-6;checks[mode]['full_subset_ap_error']=error
        if mode=='native':native_ap=ap
        saved[mode+'_ap']=ap;saved[mode+'_precision']=precision
        native_correct=base.argmax(1).cpu()==ql[sel];correct=qp.argmax(1).cpu()==ql[sel]
        reports[mode]={**data.summary(ap,precision,cached_ap),**bootstrap(ap,cached_ap,ql[sel]),'sketch_top1':float(correct.float().mean()*100),'class_repaired':int((correct&~native_correct).sum()),'class_harmed':int((~correct&native_correct).sum())}
        if mode!='cached':
            photo_prob=(100*evidence['photo_'+mode][:,0].cuda()@pb.T).softmax(-1)
            photo_correct=photo_prob.argmax(1).cpu()==gl[photo_sel]
            reports[mode]['photo_top1']=float(photo_correct.float().mean()*100)
        print(split,mode,json.dumps(reports[mode]),flush=True)
    comparisons={ref:{**bootstrap(saved['cls_cut_ap'],saved[ref+'_ap'],ql[sel]),'delta_mAP':float((saved['cls_cut_ap']-saved[ref+'_ap']).mean()*100)} for ref in ['native','value_cut','self_cut']}
    torch.save(saved,O/(split+'.pt'))
    result={'split':split,'reports':reports,'checks':checks,'comparisons':comparisons,'native_attention_mass':mass,
            'mass_columns':['mean_CLS_edge','mean_self_edge','mean_batch_max_CLS','mean_batch_max_self'],
            'parameter_hash_before':before,'parameter_hash_after':after,'selected_paths':[qpaths[i] for i in sel.tolist()],
            'photo_paths':[gpaths[i] for i in photo_sel.tolist()],'training':False,'gradients':False,'instance_labels_in_construction':False,
            'seconds':time.time()-start,'novelty':'diagnostic only; generic CLS/patch separation is prior art'}
    (O/(split+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False));print('DONE',split,flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
