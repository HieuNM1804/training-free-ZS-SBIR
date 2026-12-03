"""Matched-support contrast analysis; never a deployed two-query retrieval rule."""
from pathlib import Path
from collections import defaultdict
import hashlib, json, os, re, sys, time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'support-contrast-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from norm_data import gallery_paths
from ablation_protocol import protocol


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def query_paths(split):
    root=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    classes=json.loads((P/'sketchy/classes.json').read_text())[split];names=[]
    for shard in range(4):
        paths,_,extra=torch.load(root/f'tu-sketch-{shard}.pt',weights_only=True,map_location='cpu')
        assert extra is None
        names.extend(p for p in paths if Path(p).parent.name in classes)
    return names


def positive(x):return (x>1e-10).double()+.5*(x.abs()<=1e-10).double()


def summarize(rows, groups):
    names=list(rows);result={}
    for name,values in rows.items():
        success=positive(values);cluster=torch.stack([success[groups==i].mean() for i in groups.unique()])
        result[name]=dict(pairs=len(values),mean_margin=float(values.double().mean()),
            pair_success=float(success.mean()),support_macro_success=float(cluster.mean()),
            support_macro_se=float(cluster.std()/len(cluster)**.5),groups=len(cluster),
            ties=int((values.abs()<=1e-10).sum()))
    return result


@torch.inference_mode()
def main():
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    config=json.loads((B/'config.json').read_text());assert sha(B/'raw-text-bank.pt')==config['assets']['raw-text-bank.pt']
    source=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')['source'].double()
    deps=json.loads((Path(__file__).parent/'dependencies.json').read_text());reports={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        raw_path=P/'text-compression-audit-v1'/(split+'-raw.pt');assert sha(raw_path)==deps[split]
        archived=torch.load(raw_path,weights_only=True,map_location='cpu')
        old=json.loads((P/'text-compression-audit-v1'/(split+'.json')).read_text())
        q,g,ql,gl,coverage=load_split(split);paths=query_paths(split);gp,gn=gallery_paths(split)
        assert hashlib.sha256('\n'.join(paths).encode()).hexdigest()==coverage['sketch']['path_sha256']
        assert hashlib.sha256('\n'.join(gp).encode()).hexdigest()==coverage['photo']['path_sha256']
        assert torch.equal(g.cpu(),gn) and torch.equal(ql,archived['labels'])
        assert torch.equal(normalize(q.double(),dim=-1).cpu(),archived['features']['native'])
        g=normalize(g.double(),dim=-1);q=normalize(q.double(),dim=-1)
        cls_indices={int(c):(gl==c).nonzero().flatten().tolist() for c in gl.unique()}
        path_key=lambda i:hashlib.sha256('/'.join(Path(gp[i]).parts[-3:]).encode()).hexdigest()
        hash_order={c:sorted(ix,key=path_key) for c,ix in cls_indices.items()}
        photo_stems=[Path(p).stem for p in gp]
        sketch_stems=[re.sub(r'-[0-9]+$','',Path(p).stem) for p in paths]
        split_rows={};saved={};checks=dict(margin_sum=0.,orthogonal=0.,projection_replay=0.,explicit_assignment=0.,text_only=0.)
        for kind in ['baseline','native']:
            buckets=defaultdict(list)
            for i,key in enumerate(archived['support'][kind].sort(-1).values.tolist()):buckets[tuple(key)].append(i)
            rows={sel:defaultdict(list) for sel in ['hash_photo','shared_text_photo']}
            pair_ids=[];photo_ids={sel:[] for sel in rows};group_ids=[];group=0;excluded=0
            for words,ix in sorted(buckets.items()):
                if len(ix)<2 or ql[ix].unique().numel()<2:continue
                pairs=[(i,j) for lo,i in enumerate(ix) for j in ix[lo+1:] if ql[i]!=ql[j]]
                a=source[list(words)];contrasts=a[1:]-a[:1]
                u,s,vh=torch.linalg.svd(contrasts,full_matrices=False)
                assert int((s>max(contrasts.shape)*torch.finfo(s.dtype).eps*s[0]).sum())==7
                basis=vh.T
                # Reversing anchor order changes basis but not its span.
                ar=a.flip(0);_,_,vr=torch.linalg.svd(ar[1:]-ar[:1],full_matrices=False)
                qb=q[ix];p0=(qb@basis)@basis.T;p1=(qb@vr.T)@vr
                checks['projection_replay']=max(checks['projection_replay'],float((p0-p1).abs().max()))
                text_key='baseline_text' if kind=='baseline' else 'native_text'
                shared=normalize(archived['features'][text_key][ix[:1]].double().cuda(),dim=-1)[0]
                scores=(g@shared).cpu()
                present=ql[ix].unique().tolist()
                ranked={int(c):sorted(cls_indices[int(c)],key=lambda k:(-float(scores[k]),k)) for c in present}
                qi=torch.tensor([i for i,j in pairs],device='cuda');qj=torch.tensor([j for i,j in pairs],device='cuda')
                delta=q[qi]-q[qj];visible=(delta@basis)@basis.T;residual=delta-visible
                checks['orthogonal']=max(checks['orthogonal'],float((residual@contrasts.T).abs().max()))
                db=(normalize(archived['features']['baseline'][qi.cpu()].double().cuda(),dim=-1)-normalize(archived['features']['baseline'][qj.cpu()].double().cuda(),dim=-1))
                dp=(normalize(archived['features']['posterior'][qi.cpu()].double().cuda(),dim=-1)-normalize(archived['features']['posterior'][qj.cpu()].double().cuda(),dim=-1))
                dt=(normalize(archived['features'][text_key][qi.cpu()].double().cuda(),dim=-1)-normalize(archived['features'][text_key][qj.cpu()].double().cuda(),dim=-1))
                for selection,order in [('hash_photo',hash_order),('shared_text_photo',ranked)]:
                    chosen=[]
                    for i,j in pairs:
                        forbidden={sketch_stems[i],sketch_stems[j]} if split!='tuberlin' else set()
                        picks=[]
                        for query in [i,j]:
                            eligible=[k for k in order[int(ql[query])] if photo_stems[k] not in forbidden]
                            assert eligible;picks.append(eligible[0])
                            excluded+=int(order[int(ql[query])][0]!=eligible[0])
                        assert all(photo_stems[k] not in forbidden for k in picks);chosen.append(picks)
                    chosen=torch.tensor(chosen,device='cuda');g0=g[chosen[:,0]];g1=g[chosen[:,1]];gd=g0-g1
                    margins=dict(native_visual=(delta*gd).sum(-1),source_visible=(visible*gd).sum(-1),
                        source_invisible=(residual*gd).sum(-1),baseline=(db*gd).sum(-1),posterior=(dp*gd).sum(-1),
                        shared_unweighted=(dt*gd).sum(-1))
                    checks['text_only']=max(checks['text_only'],float(margins['shared_unweighted'].abs().max()))
                    checks['margin_sum']=max(checks['margin_sum'],float((margins['native_visual']-margins['source_visible']-margins['source_invisible']).abs().max()))
                    explicit=(q[qi]*g0).sum(-1)+(q[qj]*g1).sum(-1)-(q[qi]*g1).sum(-1)-(q[qj]*g0).sum(-1)
                    checks['explicit_assignment']=max(checks['explicit_assignment'],float((explicit-margins['native_visual']).abs().max()))
                    for name,v in margins.items():rows[selection][name].append(v.cpu())
                    for name,key in [('native_visual','native'),('baseline','baseline'),('posterior','posterior')]:
                        left=normalize(archived['features'][key][qi.cpu()].double().cuda(),dim=-1)
                        right=normalize(archived['features'][key][qj.cpu()].double().cuda(),dim=-1)
                        l=(left*gd).sum(-1);r=-(right*gd).sum(-1)
                        rows[selection][name+'_individual_left'].append(l.cpu());rows[selection][name+'_individual_right'].append(r.cpu())
                    photo_ids[selection].append(chosen.cpu())
                pair_ids.extend(pairs);group_ids.extend([group]*len(pairs));group+=1
            group_ids=torch.tensor(group_ids);assert len(pair_ids)==old['results'][kind]['cross_class_pairs']
            assert group==old['results'][kind]['mixed_class_supports']
            result={};full={}
            for selection,columns in rows.items():
                values={k:torch.cat(v) for k,v in columns.items()};joint={k:v for k,v in values.items() if '_individual_' not in k}
                result[selection]=summarize(joint,group_ids)
                for name in ['native_visual','baseline','posterior']:
                    a=values[name+'_individual_left'];b=values[name+'_individual_right']
                    result[selection][name]['both_queries_correct']=float(((a>1e-10)&(b>1e-10)).double().mean())
                wrong=values['posterior']<=1e-10
                hard_groups=group_ids[wrong]
                hard_success=positive(values['source_invisible'][wrong])
                hard_cluster=torch.stack([hard_success[hard_groups==i].mean() for i in hard_groups.unique()]) if wrong.any() else torch.empty(0)
                result[selection]['posterior_failure_residual']=dict(pairs=int(wrong.sum()),
                    success=float(hard_success.mean()) if wrong.any() else None,
                    support_groups=len(hard_cluster),
                    support_macro_success=float(hard_cluster.mean()) if len(hard_cluster) else None,
                    support_macro_se=float(hard_cluster.std()/len(hard_cluster)**.5) if len(hard_cluster)>1 else None)
                primary=result[selection]['source_invisible']
                failure=result[selection]['posterior_failure_residual']
                result[selection]['screen_passed']=(primary['support_macro_success']-.5>1.96*primary['support_macro_se'] and
                    failure['support_groups']>=10 and failure['support_macro_success']-.5>1.96*failure['support_macro_se'])
                full[selection]=dict(values=values,photo_ids=torch.cat(photo_ids[selection]))
            split_rows[kind]=dict(pairs=len(pair_ids),groups=group,source_instance_replacements=excluded,results=result)
            saved[kind]=dict(query_pairs=torch.tensor(pair_ids),group_ids=group_ids,conditions=full)
        assert max(checks.values())<1e-10,checks
        report=dict(id='support-contrast-v1',split=split,results=split_rows,checks=checks,coverage=coverage,
            primary_screen_passed=all(s['results'][k]['screen_passed'] for s in split_rows.values() for k in ['hash_photo','shared_text_photo']),
            source_instance_exclusion=split!='tuberlin',input_sha256=deps[split],protocol=protocol(),
            training=False,gradients=False,inference_changed=False,full_benchmark_retrieval=False,
            source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()})
        torch.save(saved,O/(split+'-evidence.pt'));(O/(split+'.json')).write_text(json.dumps(report,indent=2))
        reports[split]=report;print('RESULT',json.dumps(report),flush=True)
    (O/'summary.json').write_text(json.dumps(dict(id='support-contrast-v1',splits=reports,seconds=time.time()-start),indent=2))
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
