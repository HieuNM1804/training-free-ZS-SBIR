"""Descriptive vocabulary and error audit; no inference settings are changed."""
from pathlib import Path
from collections import Counter
import json,re,torch
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'concept-error-audit-v1'

def main():
    O.mkdir(exist_ok=True)
    words=json.loads((B/'words.json').read_text())
    classes=json.loads((P/'sketchy/classes.json').read_text())
    canonical=lambda s:re.sub('[^a-z0-9]','',s.lower())
    lookup={canonical(w):i for i,w in enumerate(words)};reports=[]
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        root=P/('tuberlin' if split=='tuberlin' else 'sketchy');paths=[]
        for shard in range(4):
            names,_,extra=torch.load(root/f'tu-sketch-{shard}.pt',weights_only=True)
            assert extra is None
            paths.extend(p for p in names if Path(p).parent.name in classes[split])
        data=torch.load(P/'text-mmr-fixed-v1'/(split+'-diagnostics.pt'),weights_only=True)
        ap=data['baseline_ap'];ids=data['baseline_ids'];assert len(paths)==len(ap)==len(ids)
        rows=[]
        for label in classes[split]:
            indices=torch.tensor([i for i,p in enumerate(paths) if Path(p).parent.name==label])
            selected=ids[indices];values=ap[indices];word=lookup.get(canonical(label))
            hits=(selected==word).any(-1) if word is not None else torch.zeros(len(indices),dtype=torch.bool)
            frequent=Counter(selected.flatten().tolist()).most_common(12)
            low=indices[values.argsort()[:3]].tolist()
            rows.append(dict(label=label,queries=len(indices),mAP=float(values.mean()),
                exact_public_name=words[word] if word is not None else None,
                exact_name_top1=float((selected[:,0]==word).float().mean()) if word is not None else None,
                exact_name_top8=float(hits.float().mean()) if word is not None else None,
                hit_group_mAP=float(values[hits].mean()) if hits.any() else None,
                miss_group_mAP=float(values[~hits].mean()) if (~hits).any() else None,
                frequent_concepts=[dict(word=words[i],count=n) for i,n in frequent],
                low_AP_examples=[dict(path=paths[i],ap=float(ap[i]),concepts=[words[j] for j in ids[i].tolist()]) for i in low]))
        report=dict(split=split,queries=len(paths),classes=len(rows),
            classes_with_exact_public_name=sum(r['exact_public_name'] is not None for r in rows),
            mAP=float(ap.mean()),per_class=sorted(rows,key=lambda r:r['mAP']),
            labels_used_for_analysis_only=True,inference_modified=False,
            limitation='Exact string match omits synonyms and broader concepts; missing names do not imply unrepresentable classes.')
        (O/(split+'.json')).write_text(json.dumps(report,indent=2));reports.append(report)
    (O/'comparison.json').write_text(json.dumps(reports,indent=2))
    print('CONCEPT_AUDIT',json.dumps(reports),flush=True)
if __name__=='__main__':main()
