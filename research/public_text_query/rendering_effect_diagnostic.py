from pathlib import Path
import sys,json,torch
P=Path('/kaggle/working/clip-rank');O=P/'public-rendering-effect-diagnostic';O.mkdir(exist_ok=True)
sys.path.insert(0,str(P/'contour-occupancy'));import data
torch.set_num_threads(1)
with torch.inference_mode():
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  ec=json.loads((P/'sketchy/classes.json').read_text())[split]
  data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
  _,labels,_=data.load('sketch',ec);del ec
  arrays=torch.load(P/'public-rendering-control-v23'/(split+'.pt'),weights_only=True)
  original=arrays['prompt0_ap'];classes=labels.unique();report={}
  for key in ['prompt1','prompt2','prompt3','prompt4','prompt5','prompt6']:
   delta=100*(arrays[key+'_ap']-original)
   means=torch.stack([delta[labels==c].mean() for c in classes])
   weights=torch.stack([(labels==c).sum() for c in classes]).float()
   gen=torch.Generator().manual_seed(137)
   indices=torch.randint(len(classes),(10000,len(classes)),generator=gen)
   draws=(means[indices]*weights[indices]).sum(1)/weights[indices].sum(1)
   report[key]={'mean_delta':float(delta.mean()),'macro_delta':float(means.mean()),
      'improved_queries':int((delta>0).sum()),'worsened_queries':int((delta<0).sum()),
      'improved_classes':int((means>0).sum()),'worsened_classes':int((means<0).sum()),
      'class_resampled_95_interval':torch.quantile(draws,torch.tensor([.025,.975])).tolist(),
      'class_ids':classes.tolist(),'class_delta':means.tolist()}
  interaction=100*(arrays['prompt3_ap']-arrays['prompt1_ap']-arrays['prompt2_ap']+original)
  output={'split':split,'queries':len(labels),'classes':len(classes),'diagnostic_only':True,
      'after_selection_not_confirmatory':True,'reports':report,'factorial_interaction_mean':float(interaction.mean())}
  (O/(split+'.json')).write_text(json.dumps(output,indent=2))
  print(split,{k:{a:b for a,b in v.items() if a not in ['class_ids','class_delta']} for k,v in report.items()},'interaction',float(interaction.mean()))
