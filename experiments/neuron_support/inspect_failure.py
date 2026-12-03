"""Post-result descriptive inspection; no new inference rule or tuning."""
from pathlib import Path
import hashlib,json,torch
P=Path('/kaggle/working/clip-rank');O=P/'neuron-support-v1';B=P/'baseline-k8-sum-branch/package'
torch.set_num_threads(2)
words=json.loads((B/'words.json').read_text());report={}
for split in ['sketchy_1','sketchy_2','tuberlin']:
 raw_path=O/(split+'-raw.pt');raw=torch.load(raw_path,weights_only=True,map_location='cpu');v=raw['observables'];row={}
 for name in ['native','effective_positive_support','largest_fraction']:
  selected=v[name].argmin(-1) if name=='largest_fraction' else v[name].argmax(-1)
  counts=torch.bincount(selected,minlength=len(words));num=counts.topk(5).indices
  row[name]=dict(unique_selected_words=int((counts>0).sum()),most_frequent=[dict(word=words[i],count=int(counts[i])) for i in num.tolist()],
   mean_selected_observables={k:float(value.gather(1,selected[:,None]).double().mean()) for k,value in v.items()})
 report[split]=dict(descriptive_only=True,raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),selection=row)
 print('SELECTION',split,json.dumps(row),flush=True)
(O/'concentration-failure.json').write_text(json.dumps(report,indent=2))
