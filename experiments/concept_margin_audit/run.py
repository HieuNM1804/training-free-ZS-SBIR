"""Read-only decision structure audit; labels enter summaries, never inference."""
from pathlib import Path
import json,os,re,sys,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'concept-margin-audit-v1'
sys.path[:0]=[str(B),str(P/'vocabulary-geometry-source')]
os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from predict import load_model
from text_encoder import FrozenTextEncoder

@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;O.mkdir(exist_ok=True)
    words=json.loads((B/'words.json').read_text());encoder=FrozenTextEncoder()
    raw=encoder.encode(['a sketch of a '+w+'.' for w in words]);encoder.verify()
    model=load_model('cuda');classes=json.loads((P/'sketchy/classes.json').read_text())
    canonical=lambda s:re.sub('[^a-z0-9]','',s.lower())
    lookup={canonical(w):i for i,w in enumerate(words)};reports=[]
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        q,_,labels,_,_=load_split(split)
        true_words=torch.tensor([lookup.get(canonical(c),-1) for c in classes[split]],device='cuda')[labels.cuda()]
        covered=true_words>=0;x=normalize(q.double(),dim=-1)
        x=normalize(x-(x@model.domain)@model.domain.T,dim=-1)
        x=normalize(x-(x@model.common)@model.common.T,dim=-1)
        x=normalize((x@model.input_basis)*model.input_scale,dim=-1)
        rows=[]
        for name,score in [('native_cosine',q.double()@raw.double().T),('baseline_geometry',x@model.atoms.T)]:
            ids=score.topk(8,dim=-1).indices;counts=ids[:,0].bincount(minlength=601)
            p=counts.double()/len(q);effective=float((-(p*p.clamp_min(1e-30).log()).sum()).exp())
            mask=score[covered].clone();truth=true_words[covered]
            correct=mask.gather(1,truth[:,None]).squeeze(1);mask.scatter_(1,truth[:,None],-torch.inf)
            margin=correct-mask.max(-1).values
            freq=counts.topk(10)
            rows.append(dict(condition=name,effective_top1_concepts=effective,top10_prediction_fraction=float(freq.values.sum()/len(q)),
                top1_covered=float((ids[covered,0]==truth).float().mean()),top8_covered=float((ids[covered]==truth[:,None]).any(-1).float().mean()),
                correct_margin_mean=float(margin.mean()),correct_margin_median=float(margin.median()),
                frequent_predictions=[dict(word=words[i],count=int(counts[i])) for i in freq.indices.cpu().tolist()]))
        reports.append(dict(split=split,queries=len(q),covered_queries=int(covered.sum()),results=rows))
    report=dict(reports=reports,labels_used_for_analysis_only=True,inference_modified=False,training=False,gradients=False,
        limitation='Prediction concentration is influenced by class frequencies; these statistics alone do not prove hubness causes errors.')
    (O/'report.json').write_text(json.dumps(report,indent=2));print('MARGIN_AUDIT',json.dumps(report),flush=True)
if __name__=='__main__':main()
