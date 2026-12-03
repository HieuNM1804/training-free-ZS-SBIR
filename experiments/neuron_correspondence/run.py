"""Fixed label-assisted hard-pair diagnostic; never full benchmark metrics."""
from pathlib import Path
import hashlib,json,os,re,sys,time
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize,cosine_similarity
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'neuron-correspondence-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from ablation_protocol import protocol
from native_posterior import NativePosterior
from norm_data import gallery_paths
from reader import Reader,profile,pair_scores,cosine


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def encode(reader,paths,reference,exact,split,role):
    parts={};errors={};order_error=0.;singleton_error=0.;native_error=0.;relative_error=0.;unit_error=0.
    for batch,pixels in enumerate(DataLoader(Images(paths),batch_size=32,num_workers=2,shuffle=False)):
        pixels=pixels.cuda();values,checks=reader(pixels);lo=32*batch
        error=float((values['native'].cpu()-reference[lo:lo+len(pixels)]).abs().max());native_error=max(native_error,error)
        assert error<1e-5,(split,role,batch,error)
        if exact:assert error==0.
        if batch==0:
            reverse,_=reader(pixels.flip(0));single,_=reader(pixels[:1])
            for key,v in values.items():
                oe=float((v-reverse[key].flip(0)).abs().max());se=float((v[:1]-single[key]).abs().max())
                order_error=max(order_error,oe);singleton_error=max(singleton_error,se)
                for left,right in [(v,reverse[key].flip(0)),(v[:1],single[key])]:
                    left=left.double().flatten(1);right=right.double().flatten(1)
                    relative=float(((left-right).norm(dim=-1)/left.norm(dim=-1).clamp_min(1e-20)).max())
                    unit=float((normalize(left,dim=-1)-normalize(right,dim=-1)).abs().max())
                    relative_error=max(relative_error,relative);unit_error=max(unit_error,unit)
                    assert relative<1e-5 and unit<1e-5,(key,relative,unit)
        for k,v in values.items():parts.setdefault(k,[]).append(v.cpu())
        for k,v in checks.items():errors[k]=max(errors.get(k,0.),v)
        if batch%16==0:print('ENCODE',split,role,lo,len(paths),flush=True)
    return {k:torch.cat(v) for k,v in parts.items()},dict(native=native_error,order=order_error,singleton=singleton_error,
        relative_l2=relative_error,unit_coordinate=unit_error,**errors)


def success(m):return (m>1e-7).double()+.5*(m.abs()<=1e-7).double()


def describe(m,labels,mask):
    v=m[mask];lab=labels[mask];s=success(v)
    means=torch.stack([s[lab==c].mean() for c in lab.unique()]) if len(s) else torch.empty(0)
    return dict(count=len(v),mean_margin=float(v.double().mean()) if len(v) else None,
                success=float(s.mean()) if len(s) else None,ties=int((v.abs()<=1e-7).sum()),
                classes=len(means),class_macro_success=float(means.mean()) if len(means) else None,
                class_se=float(means.std()/len(means)**.5) if len(means)>1 else None)


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=json.loads((B/'config.json').read_text());deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())
    for n in ['constants.pt','raw-text-bank.pt','words.json']:assert sha(B/n)==cfg['assets'][n]
    rp=P/'concept-roles-v1'/(split+'-evidence.pt');assert sha(rp)==deps['concept_roles'][split]
    roles=torch.load(rp,weights_only=True,map_location='cpu');cachepath=P/'layer-evidence-v1'/(split+'-sketch.pt')
    cache=torch.load(cachepath,weights_only=True,map_location='cpu');assert roles['paths']==cache['paths'] and len(cache['paths'])==1024
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    base=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
    q,g,ql,gl,coverage=load_split(split);q=q[roles['indices']];ql=ql[roles['indices']]
    assert float((q.cpu()-cache['native']).abs().max())<3e-6;q=cache['native'].cuda()
    gp,gn=gallery_paths(split);assert torch.equal(g.cpu(),gn)
    assert hashlib.sha256('\n'.join(gp).encode()).hexdigest()==coverage['photo']['path_sha256']
    query=base(q);source=normalize(bank['source'].double(),dim=-1);target=normalize(bank['target'].double(),dim=-1)
    values,ids=(normalize(q.double(),dim=-1)@bank['source'].double().T).topk(8,-1);weights=(100*values).softmax(-1)
    st=((weights[:,:,None]*source[ids]).sum(1)-source.mean(0)).float()
    tt=((weights[:,:,None]*target[ids]).sum(1)-target.mean(0)).float()
    # Labels define only which two photographs test the unchanged scorer.
    stems=[Path(p).stem for p in gp];pairs=[];reference=[];excluded=0
    for i,z in enumerate(query):
        s=cosine_similarity(z[None],g,dim=-1).cpu();valid=torch.ones(len(g),dtype=torch.bool)
        if split!='tuberlin':
            stem=re.sub(r'-[0-9]+$','',Path(cache['paths'][i]).stem)
            valid=torch.tensor([n!=stem for n in stems]);excluded+=int((~valid).sum())
        positive=(gl==ql[i])&valid;negative=(gl!=ql[i])&valid;assert positive.any() and negative.any()
        pos=int(s.masked_fill(~positive,-torch.inf).argmax());neg=int(s.masked_fill(~negative,-torch.inf).argmax())
        pairs.append([pos,neg]);reference.append(s[[pos,neg]])
    pairs=torch.tensor(pairs);reference=torch.stack(reference);selected=sorted(set(pairs.flatten().tolist()))
    remap={j:i for i,j in enumerate(selected)};local_pairs=torch.tensor([[remap[a],remap[b]] for a,b in pairs.tolist()])
    photo_paths=[gp[i] for i in selected];print('PAIRS',split,len(pairs),'unique_photos',len(selected),'native_failures',int((reference[:,0]<=reference[:,1]+1e-7).sum()),flush=True)
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck;assert digest(model)==cfg['clip_parameter_sha256']
    reader=Reader(model);qr,qchecks=encode(reader,cache['paths'],cache['native'],True,split,'sketch')
    gr,gchecks=encode(reader,photo_paths,gn[selected],False,split,'photo')
    assert digest(model)==cfg['clip_parameter_sha256'] and all(not p.requires_grad and p.grad is None for p in model.parameters())
    directions=reader.directions.detach().clone();reader.close();del reader,model
    perm=torch.randperm(3072,generator=torch.Generator().manual_seed(137)).cuda()
    # Per-image extraction and all primary text assets above are label independent.
    score_rows={};score_checks=dict(profile_sum=0.,self_cosine=0.,pair_order=0.,pair_singleton=0.)
    for lo in range(0,len(q),32):
        hi=min(lo+32,len(q));n=hi-lo;qc=qr['coefficients'][lo:hi].cuda();qt=qr['total'][lo:hi].cuda()
        local=local_pairs[lo:hi];s_text=st[lo:hi];t_text=tt[lo:hi]
        for side in [0,1]:
            gi=local[:,side];gc=gr['coefficients'][gi].cuda();gt=gr['total'][gi].cuda()
            scores,left,right=pair_scores(qc,gc,qt,gt,directions,s_text,t_text,perm)
            scores['native_visual']=cosine(qr['native'][lo:hi],gn[pairs[lo:hi,side]])
            for name,v in scores.items():score_rows.setdefault(name,[[],[]])[side].append(v.cpu())
            for prof,total,text in [(left,qt,s_text),(right,gt,t_text)]:
                score_checks['profile_sum']=max(score_checks['profile_sum'],float((prof.sum(-1)-(total*text).sum(-1)).abs().max()))
                score_checks['self_cosine']=max(score_checks['self_cosine'],float((cosine(prof,prof)-1).abs().max()))
            if lo==0 and side==0:
                rev,_,_=pair_scores(qc.flip(0),gc.flip(0),qt.flip(0),gt.flip(0),directions,s_text.flip(0),t_text.flip(0),perm)
                single,_,_=pair_scores(qc[:1],gc[:1],qt[:1],gt[:1],directions,s_text[:1],t_text[:1],perm)
                for key in rev:
                    score_checks['pair_order']=max(score_checks['pair_order'],float((rev[key].flip(0)-scores[key]).abs().max()))
                    score_checks['pair_singleton']=max(score_checks['pair_singleton'],float((single[key]-scores[key][:1]).abs().max()))
        if lo%256==0:print('SCORE',split,lo,flush=True)
    assert max(score_checks.values())<1e-5,score_checks
    scores={k:torch.stack([torch.cat(a),torch.cat(b)],-1) for k,(a,b) in score_rows.items()};scores['native_posterior']=reference.double()
    # Privileged direction is kept as a separate oracle diagnostic, never mixed into primary scores.
    truth=roles['truth'];covered=truth>=0;oracle=torch.full((len(q),2),torch.nan,dtype=torch.float64)
    covered_ix=covered.nonzero().flatten()
    for ix in covered_ix.split(32):
        t=truth[ix].cuda();s_text=(source[t]-source.mean(0)).float();t_text=(target[t]-target.mean(0)).float()
        qc=qr['coefficients'][ix].cuda();qt=qr['total'][ix].cuda()
        for side in [0,1]:
            gi=local_pairs[ix,side];sc,_,_=pair_scores(qc,gr['coefficients'][gi].cuda(),qt,gr['total'][gi].cuda(),directions,s_text,t_text,perm)
            oracle[ix,side]=sc['neuron_text'].cpu()
    scores['oracle_public_name']=oracle
    margins={k:v[:,0]-v[:,1] for k,v in scores.items()};failed=margins['native_posterior']<=1e-7
    native_correct=covered&(ids[:,0].cpu()==truth)
    groups=dict(all=torch.ones(len(q),dtype=torch.bool),native_failure=failed,native_success=~failed,
                covered_correct=native_correct,covered_wrong=covered&~native_correct,uncovered=~covered)
    results={name:{k:describe(m,ql,mask&torch.isfinite(m)) for k,mask in groups.items()} for name,m in margins.items()}
    primary=results['neuron_text'];controls=['native_visual','coefficients_only','collapsed_path','permuted_neurons']
    passed=(primary['all']['class_macro_success']>results['native_posterior']['all']['class_macro_success'] and
            primary['native_failure']['class_macro_success']>.5 and
            all(primary['native_failure']['class_macro_success']>results[c]['native_failure']['class_macro_success'] for c in controls))
    rawpath=O/(split+'-raw.pt');torch.save(dict(query=qr,photo=gr,query_paths=cache['paths'],photo_paths=photo_paths,
        directions=directions.cpu(),selected_gallery_ids=torch.tensor(selected),local_pairs=local_pairs),rawpath)
    report=dict(id='neuron-correspondence-v1',split=split,queries=len(q),official_gallery=len(g),encoded_photos=len(selected),
                source_instance_excluded=split!='tuberlin',excluded_source_matches=excluded,results=results,gate_passed=passed,
                encoding_checks=dict(sketch=qchecks,photo=gchecks),score_checks=score_checks,
                duplicate_feature_pairs=int((gn[pairs[:,0]]==gn[pairs[:,1]]).all(-1).sum()),
                coverage=coverage,protocol=protocol(),parameter_sha256=cfg['clip_parameter_sha256'],
                input_sha256=dict(query_cache=sha(cachepath),concept_roles=deps['concept_roles'][split]),
                raw_remote=dict(path=str(rawpath),bytes=rawpath.stat().st_size,sha256=sha(rawpath)),
                source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
                training=False,gradients=False,augmentation=False,ensemble=False,full_benchmark=False,diagnostic_only=True,
                labels_used_for_pair_selection=True,labels_used_for_primary_score=False,seconds=time.time()-start)
    torch.save(dict(scores=scores,margins=margins,groups=groups,labels=ql,truth=truth,query_paths=cache['paths'],
                    photo_paths=photo_paths,pairs=pairs,local_pairs=local_pairs,selected_gallery_ids=torch.tensor(selected),ids=ids.cpu(),weights=weights.cpu()),O/(split+'-evidence.pt'))
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('RESULT',split,json.dumps(dict(gate_passed=passed,results=results)),flush=True)
    print('COMPLETE',split,flush=True)


if __name__=='__main__':main(sys.argv[1])
