"""Post hoc label-aware diagnosis; no inference settings are changed."""
from pathlib import Path
import json,torch
P=Path('/kaggle/working/clip-rank');O=P/'caption-context-v1'

@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    bank=torch.load(O/'caption-bank.pt',map_location='cuda',weights_only=True)
    support=bank['support'];frequency=support.sum(0).cpu();reports=[]
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        old=torch.load(O/(split+'-evidence.pt'),weights_only=True)
        roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True)
        q=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)['native'].cuda()
        assert old['paths']==roles['paths']
        truth=roles['truth'];covered=truth>=0;present=covered.clone();present[covered]=frequency[truth[covered]]>0
        selection=old['selection'];mask=selection['support'];retained=torch.zeros(1024,dtype=torch.bool)
        retained[covered]=mask[covered,truth[covered]]
        ranks=torch.full((1024,),100001,dtype=torch.long)
        for lo in range(0,1024,128):
            hi=min(lo+128,1024);scores=q[lo:hi]@bank['features'].T
            assert torch.equal(scores.topk(8,dim=-1).indices.cpu(),selection['caption_ids'][lo:hi])
            eligible=present[lo:hi];indices=torch.where(eligible)[0]
            if len(indices):
                match=support[:,truth[lo:hi][indices].cuda()].T
                best=scores[indices.cuda()].masked_fill(~match,-torch.inf).max(-1).values
                ranks[lo+indices]=(1+(scores[indices.cuda()]>best[:,None]).sum(-1)).cpu()
        mass=(roles['weights']*mask.gather(1,roles['ids'])).sum(-1)
        groups=dict(retained_true=covered&retained,omitted_but_in_corpus=present&~retained,absent_from_corpus=covered&~present,uncovered=~covered)
        ap=old['results']['native']['ap'];changed=old['results']['caption_filtered']['ap'];rows={}
        for name,m in groups.items():
            rows[name]=dict(count=int(m.sum()),native_mAP=float(ap[m].mean()) if m.any() else None,filtered_mAP=float(changed[m].mean()) if m.any() else None,retained_native_mass=float(mass[m].mean()) if m.any() else None)
        rank_values=ranks[present].double()
        r=dict(split=split,diagnostic_only=True,groups=rows,matching_caption_rank_quantiles=torch.quantile(rank_values,torch.tensor([.25,.5,.75,.9],dtype=torch.float64)).tolist(),median_corpus_occurrences=float(frequency[truth[present]].double().median()),settings_changed=False)
        reports.append(r);print('RETENTION_AUDIT',json.dumps(r),flush=True)
    (O/'retention-audit.json').write_text(json.dumps(reports,indent=2))

if __name__=='__main__':main()
