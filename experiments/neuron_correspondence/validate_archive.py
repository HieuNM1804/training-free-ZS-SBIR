"""Independent saved-score replay and compact archival, executed on Kaggle only."""
from pathlib import Path
import hashlib,json,os,sys,zipfile
import torch
from torch.nn.functional import normalize,cosine_similarity
P=Path('/kaggle/working/clip-rank');O=P/'neuron-correspondence-v1';B=P/'baseline-k8-sum-branch/package'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def process(pid):
    p=Path('/proc')/str(pid)/'stat'
    return p.read_text().split(') ',1)[1].split()[0] if p.exists() else 'missing'


@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    pipeline=json.loads((O/'pipeline.json').read_text());assert pipeline['phase']=='complete'
    state=process(pipeline['pid']);assert state in ['Z','missing'],state
    source=Path(pipeline['source']);sys.path.insert(0,str(B));sys.path.insert(0,str(source));os.environ['SBIR_DATA_ROOT']=str(P)
    from native_posterior import NativePosterior
    from norm_data import gallery_paths
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    source_text=normalize(bank['source'].double(),dim=-1);target_text=normalize(bank['target'].double(),dim=-1)
    base=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
    reports={};checks={};table={};raws={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        r=json.loads((O/(split+'.json')).read_text());reports[split]=r
        for n,h in r['source_sha256'].items():assert sha(source/n)==h,(split,n)
        path=Path(r['raw_remote']['path']);assert sha(path)==r['raw_remote']['sha256']
        raw=torch.load(path,weights_only=True,map_location='cpu');e=torch.load(O/(split+'-evidence.pt'),weights_only=True,map_location='cpu')
        gp,gn=gallery_paths(split);q=raw['query']['native'].cuda();d=raw['directions'].double().cuda()
        assert [gp[j] for j in raw['selected_gallery_ids']]==raw['photo_paths']==e['photo_paths']
        assert torch.equal(raw['selected_gallery_ids'][raw['local_pairs']],e['pairs'])
        assert raw['query_paths']==e['query_paths']
        values,ids=(normalize(q.double(),dim=-1)@bank['source'].double().T).topk(8,-1);weights=(100*values).softmax(-1)
        assert torch.equal(ids.cpu(),e['ids']) and torch.equal(weights.cpu(),e['weights'])
        st=((weights[:,:,None]*source_text[ids]).sum(1)-source_text.mean(0)).float().double()
        tt=((weights[:,:,None]*target_text[ids]).sum(1)-target_text.mean(0)).float().double()
        recovered={};perm=torch.randperm(3072,generator=torch.Generator().manual_seed(137)).cuda()
        for lo in range(0,len(q),32):
            hi=min(lo+32,len(q));qc=raw['query']['coefficients'][lo:hi].double().cuda();qt=raw['query']['total'][lo:hi].double().cuda()
            left=torch.einsum('bhm,hmd,bd->bm',qc,d,st[lo:hi])
            for side in [0,1]:
                gi=raw['local_pairs'][lo:hi,side];gc=raw['photo']['coefficients'][gi].double().cuda();gt=raw['photo']['total'][gi].double().cuda()
                right=torch.einsum('bhm,hmd,bd->bm',gc,d,tt[lo:hi])
                rows=dict(neuron_text=cosine_similarity(left,right,dim=-1),
                    permuted_neurons=cosine_similarity(left,right[:,perm],dim=-1),
                    coefficients_only=cosine_similarity(qc.flatten(1),gc.flatten(1),dim=-1),
                    collapsed_path=cosine_similarity(qt,gt,dim=-1),
                    native_visual=cosine_similarity(q[lo:hi].double(),gn[e['pairs'][lo:hi,side]].double().cuda(),dim=-1))
                for name,v in rows.items():recovered.setdefault(name,[[],[]])[side].append(v.cpu())
        recovered={k:torch.stack([torch.cat(a),torch.cat(b)],-1) for k,(a,b) in recovered.items()}
        recovered['native_posterior']=cosine_similarity(base(q)[:,None,:],gn[e['pairs']].cuda(),dim=-1).double().cpu()
        errors={k:float((v-e['scores'][k]).abs().max()) for k,v in recovered.items()};assert max(errors.values())<1e-6,errors
        disagreement={}
        for name,v in recovered.items():
            m=v[:,0]-v[:,1];saved=e['margins'][name]
            tag=lambda x:(x>1e-7).double()+.5*(x.abs()<=1e-7).double()
            disagreement[name]=int((tag(m)!=tag(saved)).sum())
        assert not any(disagreement.values()),disagreement
        # Recompute success and class-balanced success from saved margins without importing the experiment summarizer.
        metric_error=0.
        for name,margin in e['margins'].items():
            assert torch.allclose(margin,e['scores'][name][:,0]-e['scores'][name][:,1],equal_nan=True,atol=0,rtol=0)
            for group,mask in e['groups'].items():
                selected=mask&torch.isfinite(margin);m=margin[selected];labels=e['labels'][selected]
                success=(m>1e-7).double()+.5*(m.abs()<=1e-7).double();record=r['results'][name][group]
                assert len(m)==record['count']
                if len(m):
                    macro=torch.stack([success[labels==c].mean() for c in labels.unique()]).mean()
                    metric_error=max(metric_error,abs(float(success.mean())-record['success']),abs(float(macro)-record['class_macro_success']))
        assert metric_error<1e-15,metric_error
        p=r['results']['neuron_text'];controls=['native_visual','coefficients_only','collapsed_path','permuted_neurons']
        gate=(p['all']['class_macro_success']>r['results']['native_posterior']['all']['class_macro_success'] and
              p['native_failure']['class_macro_success']>.5 and
              all(p['native_failure']['class_macro_success']>r['results'][c]['native_failure']['class_macro_success'] for c in controls))
        assert gate==r['gate_passed']
        checks[split]=dict(score_max_error=errors,decision_disagreement=disagreement,metric_max_error=metric_error,source_exact=True)
        table[split]={name:{g:row[g]['class_macro_success'] for g in ['all','native_failure','covered_wrong']} for name,row in r['results'].items()}
        raws[split]=r['raw_remote'];print('VERIFIED',split,json.dumps(checks[split]),flush=True)
        del raw,e,d,q
    summary=dict(id='neuron-correspondence-v1',status='complete',pid=pipeline['pid'],process_state=state,
        gate_passed=all(r['gate_passed'] for r in reports.values()),split_gates={s:r['gate_passed'] for s,r in reports.items()},
        table=table,checks=checks,raw_remote=raws,encoding_checks={s:r['encoding_checks'] for s,r in reports.items()},
        score_checks={s:r['score_checks'] for s,r in reports.items()},
        query_counts={s:r['queries'] for s,r in reports.items()},encoded_photos={s:r['encoded_photos'] for s,r in reports.items()},
        native_failed_counts={s:r['results']['neuron_text']['native_failure']['count'] for s,r in reports.items()},
        full_benchmark=False,diagnostic_only=True,labels_used_for_pair_selection=True,labels_used_for_primary_score=False,
        training=False,gradients=False,augmentation=False,ensemble=False,
        limits='Label-assisted best-positive versus best-negative pair selection; no retrieval mAP or full-ranking claim. Frozen value-routing attribution omits downstream nonlinear and QK effects. Class SE is descriptive. Benchmarks have been repeatedly inspected.')
    (O/'compact-summary.json').write_text(json.dumps(summary,indent=2))
    members={str(p.relative_to(P)):p.read_bytes() for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
             (p.suffix in ['.json','.py','.log'] or p.name.endswith('-evidence.pt'))}
    a=O/'evidence.zip'
    with zipfile.ZipFile(a,'w',zipfile.ZIP_DEFLATED) as z:
        for n,b in members.items():z.writestr(n,b)
        z.writestr('manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in members.items()}))
    print('SUMMARY',json.dumps(summary),flush=True)
    print('ARCHIVE',json.dumps(dict(path=str(a),bytes=a.stat().st_size,sha256=sha(a),members=len(members))),flush=True)


if __name__=='__main__':main()
