from pathlib import Path
import sys,json,torch
from strict_lexical_selection import choose_public_source
from text_encoder import FrozenTextEncoder
from lean_projection import project
P=Path('/kaggle/working/clip-rank');O=P/'strict-seen-lexical-v1'
@torch.inference_mode()
def run(dataset):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 root=P/'strict-seen-development'/dataset
 qd=torch.load(root/'sketch.pt',weights_only=True);gd=torch.load(root/'photo.pt',weights_only=True)
 q=qd['features'].cuda();g=gd['features'].cuda();ql=qd['labels'];gl=gd['labels']
 words=json.loads((P/'words.json').read_text());enc=FrozenTextEncoder()
 settings=json.loads((P/'strict-seen-language-v1/selected.json').read_text())
 source_prompt=settings['source_prompt'];target_prompt=settings['target_prompt']
 target=enc.encode([target_prompt.format(w) for w in words]).double()
 original=enc.encode([source_prompt.format(w) for w in words])
 selected,records=choose_public_source(words,enc,source_prompt,target_prompt)
 table=(100*project(g,target)).log_softmax(1);reports={};arrays={}
 for name,source in [('original',original),('text_selected',selected)]:
  qs=project(q,source.double());aps=[];rank=torch.arange(1,len(g)+1)
  for lo in range(0,len(q),16):
   scores=(table[None,:,:]+100*qs[lo:lo+16,None,:]).amax(2)
   order=scores.argsort(1,descending=True).cpu();hits=(gl[order]==ql[lo:lo+len(order),None]).float()
   aps.append((hits.cumsum(1)/rank*hits).sum(1)/hits.sum(1).clamp_min(1))
  ap=torch.cat(aps);arrays[name]=ap;macro=torch.stack([ap[ql==c].mean() for c in ql.unique()]).mean()
  reports[name]={'macro_mAP':float(macro*100),'micro_mAP':float(ap.mean()*100)}
  print(dataset,name,reports[name],flush=True)
 enc.verify();torch.save(arrays,O/(dataset+'.pt'))
 (O/(dataset+'.json')).write_text(json.dumps({'dataset':dataset,'reports':reports,'development_only':True,'records':records},indent=2))
if __name__=='__main__':run(sys.argv[1])
