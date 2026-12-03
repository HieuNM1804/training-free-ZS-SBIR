"""Independently check pair aggregation and report exact cosine normalization."""
from pathlib import Path
from collections import defaultdict
import json, hashlib, torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'text-compression-audit-v1'


@torch.inference_mode()
def main():
    torch.set_num_threads(2);checks={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        raw=O/(split+'-raw.pt');e=torch.load(raw,weights_only=True,map_location='cpu')
        labels=e['labels'];report=json.loads((O/(split+'.json')).read_text());checks[split]={}
        compact=dict(support=e['support'],labels=labels)
        torch.save(compact,O/(split+'-compact.pt'))
        for kind in ['baseline','native']:
            buckets=defaultdict(list)
            for i,key in enumerate(e['support'][kind].sort(-1).values.tolist()):buckets[tuple(key)].append(i)
            reps=dict(native_visual='native',unweighted_text='baseline_text' if kind=='baseline' else 'native_text',
                      actual_query='baseline' if kind=='baseline' else 'posterior')
            if kind=='native':reps['weighted_text']='native_weighted_text'
            sums={k:dict(all=0.,same=0.,cross=0.) for k in reps};counts=dict(all=0,same=0,cross=0)
            max_algebra_error=0.
            for ix in buckets.values():
                if len(ix)<2:continue
                ii,jj=torch.triu_indices(len(ix),len(ix),1);same=labels[ix][ii]==labels[ix][jj]
                counts['all']+=len(ii);counts['same']+=int(same.sum());counts['cross']+=int((~same).sum())
                for name,key in reps.items():
                    a=normalize(e['features'][key][ix].double(),dim=-1)
                    cosine=(a[ii]*a[jj]).sum(-1)
                    algebra=(a.sum(0).square().sum()-a.square().sum())/2
                    max_algebra_error=max(max_algebra_error,abs(float(cosine.sum()-algebra)))
                    for group,mask in [('all',torch.ones_like(same)),('same',same),('cross',~same)]:
                        sums[name][group]+=float((1-cosine[mask]).sum())
            old=report['results'][kind]
            assert counts['all']==old['pair_count'] and counts['same']==old['same_class_pairs'] and counts['cross']==old['cross_class_pairs']
            corrected={k:{g:None if not counts[g] else v[g]/counts[g] for g in counts} for k,v in sums.items()}
            discrepancy=max(abs(v[g]-old['mean_pair_cosine_distance'][k][g]) for k,v in corrected.items() for g in counts if counts[g])
            assert max_algebra_error<1e-7 and discrepancy<1e-6
            checks[split][kind]=dict(explicit_pair_counts=counts,aggregate_identity_max_error=max_algebra_error,
                double_renormalized_mean_pair_cosine_distance=corrected,
                original_unit_dot_vs_exact_cosine_max_discrepancy=discrepancy)
        checks[split]['raw_remote']=dict(path=str(raw),bytes=raw.stat().st_size,sha256=hashlib.sha256(raw.read_bytes()).hexdigest())
    result=dict(note='Original reports use dot products of saved normalized vectors. This independent enumeration renormalizes in float64 and measures exact cosine; retain both and disclose the tiny FP32 unit-norm discrepancy.',checks=checks)
    (O/'pair-validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
