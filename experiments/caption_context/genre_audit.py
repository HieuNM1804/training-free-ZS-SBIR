"""Check generic depiction terms in retrieved captions; descriptive only."""
from pathlib import Path
import json,re,torch
P=Path('/kaggle/working/clip-rank');O=P/'caption-context-v1'
GENRE={'sketch','drawing','illustration','cartoon','vector','logo','icon','outline','silhouette'}

def correlation(x,y):
    x=x.double()-x.double().mean();y=y.double()-y.double().mean()
    return float((x*y).sum()/(x.norm()*y.norm()).clamp_min(1e-30))

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    captions=json.loads((P/'caption-context-corpus/captions.json').read_text())
    genre=torch.tensor([bool(set(re.findall('[a-z]+',c.lower()))&GENRE) for c in captions])
    reports=[]
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        old=torch.load(O/(split+'-evidence.pt'),weights_only=True)
        roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True)
        ids=old['selection']['caption_ids'];fraction=genre[ids].double().mean(-1)
        truth=roles['truth'];covered=truth>=0
        kept=torch.zeros(1024,dtype=torch.bool);kept[covered]=old['selection']['support'][covered,truth[covered]]
        ap=old['results']['native']['ap'];delta=old['results']['caption_filtered']['ap']-ap
        rows={}
        for name,mask in dict(retained=covered&kept,omitted=covered&~kept,uncovered=~covered).items():
            rows[name]=dict(count=int(mask.sum()),genre_fraction=float(fraction[mask].mean()),native_mAP=float(ap[mask].mean()),delta_mAP=float(delta[mask].mean()))
        examples=[]
        for index in torch.where(covered&~kept)[0][:5]:
            i=int(index);examples.append(dict(path=old['paths'][i],top_captions=[captions[int(j)] for j in ids[i,:3]],native_mAP=float(ap[i])))
        result=dict(split=split,diagnostic_only=True,genre_terms=sorted(GENRE),corpus_genre_fraction=float(genre.double().mean()),retrieved_genre_fraction=float(fraction.mean()),genre_ap_correlation=correlation(fraction,ap),genre_delta_correlation=correlation(fraction,delta),groups=rows,examples=examples,settings_changed=False)
        reports.append(result);print('GENRE',json.dumps(result),flush=True)
    (O/'genre-audit.json').write_text(json.dumps(reports,indent=2))

if __name__=='__main__':main()
