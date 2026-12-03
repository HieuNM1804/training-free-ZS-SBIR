"""Stage-specific semantic readout diagnostics; no candidate inference method."""
from pathlib import Path
import hashlib,json,re,sys,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'decision-preservation-v1'
sys.path.insert(0,str(B))
from query import Baseline
from native_posterior import NativePosterior
from vector_query import vector_query


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def finish(base,v):
    return normalize(((v@base.output_basis)*base.output_scale)@base.output_basis.T,dim=-1)


def stages(base,x,source,target,ids,weights):
    x=normalize(x.double(),dim=-1)
    z=normalize(x-(x@base.domain)@base.domain.T,dim=-1)
    z=normalize(z-(z@base.common)@base.common.T,dim=-1)
    z=normalize((z@base.input_basis)*base.input_scale,dim=-1)
    transport=(z@base.rotation_left)@base.rotation_right
    target_sum=(8*weights[:,:,None]*base.target[ids]).sum(1)
    reps=dict(source_mix=normalize((weights[:,:,None]*source[ids]).sum(1),dim=-1),
              raw_target_mix=normalize((weights[:,:,None]*target[ids]).sum(1),dim=-1),
              geometry_text=finish(base,target_sum),
              posterior=normalize(finish(base,.9*target_sum+.1*transport),dim=-1).float())
    obs={}
    for name,v in reps.items():
        probes=normalize(source,dim=-1) if name=='source_mix' else target
        scores=normalize(v.double(),dim=-1)@probes.T
        local=scores.gather(1,ids)
        all_winner=scores.argmax(-1);local_winner=ids.gather(1,local.argmax(-1)[:,None]).squeeze(1)
        obs[name]=dict(all_winner=all_winner.cpu(),local_winner=local_winner.cpu(),
                       outside_support=(~(all_winner[:,None]==ids).any(-1)).cpu(),
                       winner_rank=((scores>scores.gather(1,ids[:,:1])).sum(-1)+1).cpu())
    t=target[ids];gram=t@t.transpose(-1,-2)
    readout=(weights[:,None,:]@gram).squeeze(1)
    gaps=readout[:,:1]-readout[:,1:]
    pair=(weights[:,:1]-weights[:,1:])*(1-gram[:,0,1:])
    others=[]
    for r in range(1,8):
        keep=[j for j in range(8) if j not in [0,r]]
        others.append((weights[:,keep]*(gram[:,keep,0]-gram[:,keep,r])).sum(-1))
    others=torch.stack(others,-1)
    identity=float((gaps-pair-others).abs().max())
    assert identity<1e-12 and float(pair.min())>=-1e-14
    # Direct matrix dot independently reconstructs the selected Gram responses.
    direct=((weights[:,:,None]*t).sum(1)[:,None,:]@t.transpose(-1,-2)).squeeze(1)
    direct_error=float((direct-readout).abs().max());assert direct_error<1e-12
    obs['interference']=dict(gap=gaps.cpu(),two_anchor=pair.cpu(),other_anchors=others.cpu())
    return obs,reps,dict(gap_identity=identity,direct_gram=direct_error)


def concatenate(parts):
    return {stage:{name:torch.cat([p[stage][name] for p in parts]) for name in parts[0][stage]} for stage in parts[0]}


def mean(v):return float(v.double().mean()) if v.numel() else None


def utility(mask,ap,ap1,labels):
    values=ap1[mask]-ap[mask]
    class_values=torch.stack([values[labels[mask]==c].double().mean() for c in labels[mask].unique()]) if mask.any() else torch.empty(0)
    return dict(count=int(mask.sum()),native_AP=mean(ap[mask]),top1_AP=mean(ap1[mask]),
                paired_delta=mean(values),class_count=len(class_values),class_macro_delta=mean(class_values),
                maximum_whole_sample_AP_gain=float((1-ap[mask]).double().sum()/len(ap)),
                whole_sample_gain_from_top1=float(values.double().sum()/len(ap)))


def summarize(obs,ids,truth,labels,ap=None,ap1=None):
    covered=truth>=0;correct=covered&(ids[:,0]==truth);rows={}
    for name,v in obs.items():
        if name=='interference':continue
        row=dict(outside_support=int(v['outside_support'].sum()),winner_rank_mean=mean(v['winner_rank']),readouts={})
        for key in ['all_winner','local_winner']:
            winner=v[key];after=covered&(winner==truth)
            masks=dict(correct_kept=correct&after,correct_lost=correct&~after,
                       wrong_recovered=covered&~correct&after,wrong_kept=covered&~correct&~after,uncovered=~covered)
            entry=dict(changed_from_native=int((winner!=ids[:,0]).sum()),correct_covered=int(after.sum()),
                       cohorts={k:int(m.sum()) for k,m in masks.items()},
                       absolute_AP_gain_bound_if_only_correct_lost_fixed=float(masks['correct_lost'].double().mean()))
            if ap is not None:entry['utility']={k:utility(m,ap,ap1,labels) for k,m in masks.items()}
            row['readouts'][key]=entry
        rows[name]=row
    return dict(queries=len(ids),covered=int(covered.sum()),native_correct=int(correct.sum()),stages=rows,
                raw_target_interference=dict(queries_with_negative_gap=int((obs['interference']['gap']< -1e-12).any(-1).sum()),
                    negative_comparisons=int((obs['interference']['gap']< -1e-12).sum()),
                    minimum_two_anchor_term=float(obs['interference']['two_anchor'].min())))


@torch.inference_mode()
def main():
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    deps=json.loads((Path(__file__).parent/'dependencies.json').read_text());cfg=json.loads((B/'config.json').read_text())
    for n in ['constants.pt','raw-text-bank.pt','words.json']:assert sha(B/n)==cfg['assets'][n]
    constants=torch.load(B/'constants.pt',weights_only=True,map_location='cuda')
    base=Baseline(constants);bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    source=bank['source'].double();target=normalize(bank['target'].double(),dim=-1)
    posterior=NativePosterior(constants,bank['source'],100.)
    words=json.loads((B/'words.json').read_text());canon=lambda s:re.sub('[^a-z0-9]','',s.lower())
    lookup={canon(w):i for i,w in enumerate(words)};reports={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        p=P/'text-compression-audit-v1'/(split+'-raw.pt');assert sha(p)==deps['compression'][split]
        raw=torch.load(p,weights_only=True,map_location='cpu');x=raw['features']['native']
        prior=json.loads((P/'text-compression-audit-v1'/(split+'.json')).read_text())
        parts=[];chosen=[];prob=[];checks=dict(posterior_archive=0.,posterior_implementation=0.,gap_identity=0.,direct_gram=0.)
        for lo in range(0,len(x),128):
            q=x[lo:lo+128].cuda();values,ids=(normalize(q,dim=-1)@source.T).topk(8,-1);weights=(100*values).softmax(-1)
            obs,reps,ck=stages(base,q,source,target,ids,weights)
            checks['posterior_archive']=max(checks['posterior_archive'],float((reps['posterior'].cpu()-raw['features']['posterior'][lo:lo+len(q)]).abs().max()))
            checks['posterior_implementation']=max(checks['posterior_implementation'],float((reps['posterior']-posterior(q)).abs().max()))
            for k,v in ck.items():checks[k]=max(checks[k],v)
            parts.append(obs);chosen.append(ids.cpu());prob.append(weights.cpu())
        all_obs=concatenate(parts);ids=torch.cat(chosen);weights=torch.cat(prob)
        assert torch.equal(ids,raw['support']['native']) and checks['posterior_archive']<1e-7 and checks['posterior_implementation']==0,checks
        # Names and labels first affect analysis after all representations and winners exist.
        classes=json.loads((P/'sketchy/classes.json').read_text())[split];labels=raw['labels']
        truth=torch.tensor([lookup.get(canon(classes[i]),-1) for i in labels.tolist()])
        all_report=summarize(all_obs,ids,truth,labels)
        ep=P/'concept-roles-v1'/(split+'-evidence.pt');assert sha(ep)==deps['concept_roles'][split]
        pilot=torch.load(ep,weights_only=True,map_location='cpu');ix=pilot['indices']
        assert torch.equal(truth[ix],pilot['truth']) and torch.equal(ids[ix],pilot['ids'])
        pilot_parts=[];pilot_vector_error=0.;weight_error=0.
        for lo in range(0,len(ix),128):
            q=x[ix[lo:lo+128]].cuda();chosen=pilot['ids'][lo:lo+len(q)].cuda();w=pilot['weights'][lo:lo+len(q)].cuda()
            # Reuse historical coefficients exactly; no AP transfer between changed posteriors.
            obs,reps,ck=stages(base,q,source,target,chosen,w)
            probs=torch.zeros(len(q),601,dtype=torch.float64,device='cuda').scatter_(1,chosen,w)
            independent=vector_query(base,q,probs)
            pilot_vector_error=max(pilot_vector_error,float((independent-reps['posterior']).abs().max()))
            selected=(normalize(q,dim=-1)@normalize(source,dim=-1).T).topk(8,-1)
            assert torch.equal(selected.indices,chosen)
            weight_error=max(weight_error,float(((100*selected.values).softmax(-1)-w).abs().max()))
            pilot_parts.append(obs)
        assert pilot_vector_error<1e-7 and weight_error<1e-12,(pilot_vector_error,weight_error)
        pilot_obs=concatenate(pilot_parts);ap=pilot['results']['native']['ap'];ap1=pilot['results']['top1_only']['ap']
        pilot_report=summarize(pilot_obs,pilot['ids'],pilot['truth'],labels[ix],ap,ap1)
        checks.update(pilot_vector_replay=pilot_vector_error,pilot_coefficients_replay=weight_error,
                      raw_vs_renormalized_source_weight_max=float((weights[ix]-pilot['weights']).abs().max()))
        report=dict(id='decision-preservation-v1',split=split,all_queries=all_report,pilot=pilot_report,
                    checks=checks,coverage=prior['coverage'],protocol=prior['protocol'],input_sha256=dict(compression=deps['compression'][split],concept_roles=deps['concept_roles'][split]),
                    archived_AP_reused=True,new_retrieval_scores=False,training=False,gradients=False,inference_changed=False,full_benchmark_retrieval=False)
        reports[split]=report;(O/(split+'.json')).write_text(json.dumps(report,indent=2))
        torch.save(dict(all_query_observations=all_obs,ids=ids,weights=weights,truth=truth,labels=labels,
                        pilot_observations=pilot_obs,pilot_indices=ix,pilot_native_AP=ap,pilot_top1_AP=ap1),O/(split+'-evidence.pt'))
        row=all_report['stages']['posterior']['readouts']['all_winner'];u=pilot_report['stages']['posterior']['readouts']['all_winner']['utility']['correct_lost']
        print('RESULT',split,json.dumps(dict(queries=len(x),posterior_transitions=row['cohorts'],pilot_correct_lost=u,checks=checks)),flush=True)
    summary=dict(id='decision-preservation-v1',splits=reports,source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},
                 seconds=time.time()-start,training=False,inference_changed=False,full_benchmark_retrieval=False)
    (O/'summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',flush=True)


if __name__=='__main__':main()
