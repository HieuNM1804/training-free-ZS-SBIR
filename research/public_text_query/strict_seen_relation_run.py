from pathlib import Path
import sys,json,torch
from nltk.corpus import wordnet as wn
from text_encoder import FrozenTextEncoder
from lean_projection import project
P=Path('/kaggle/working/clip-rank');O=P/'strict-seen-relation-v1'
def parent(word):
 senses=wn.synsets(word.replace(' ','_'),pos=wn.NOUN)
 if not senses:return word
 nodes=sorted(senses[0].hypernyms()+senses[0].instance_hypernyms(),key=lambda s:s.name())
 if not nodes or nodes[0].min_depth()<3:return word
 return nodes[0].lemma_names()[0].replace('_',' ')
@torch.inference_mode()
def run(dataset):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 root=P/'strict-seen-development'/dataset
 qd=torch.load(root/'sketch.pt',weights_only=True);gd=torch.load(root/'photo.pt',weights_only=True)
 q=qd['features'].cuda();g=gd['features'].cuda();ql=qd['labels'];gl=gd['labels']
 words=json.loads((P/'words.json').read_text());parents=[parent(w) for w in words]
 related=[w if w==p else w+' ('+p+')' for w,p in zip(words,parents)]
 enc=FrozenTextEncoder();cfg=json.loads((P/'strict-seen-language-v1/selected.json').read_text())
 sources={name:project(q,enc.encode([cfg['source_prompt'].format(w) for w in names]).double()) for name,names in [('native',words),('parent',parents),('context',related)]}
 targets={name:(100*project(g,enc.encode([cfg['target_prompt'].format(w) for w in names]).double())).log_softmax(1) for name,names in [('native',words),('context',related)]}
 reports={};arrays={};rank=torch.arange(1,len(g)+1)
 for source in sources:
  for target in targets:
   key=source+'_'+target;aps=[]
   for lo in range(0,len(q),16):
    score=(targets[target][None,:,:]+100*sources[source][lo:lo+16,None,:]).amax(2)
    order=score.argsort(1,descending=True).cpu();hits=(gl[order]==ql[lo:lo+len(order),None]).float()
    aps.append((hits.cumsum(1)/rank*hits).sum(1)/hits.sum(1).clamp_min(1))
   ap=torch.cat(aps);arrays[key]=ap
   reports[key]={'macro_mAP':float(torch.stack([ap[ql==c].mean() for c in ql.unique()]).mean()*100)}
   print(dataset,key,reports[key],flush=True)
 enc.verify();torch.save(arrays,O/(dataset+'.pt'))
 (O/(dataset+'.json')).write_text(json.dumps({'dataset':dataset,'reports':reports,'development_only':True,'parents':parents,'words':words},indent=2))
if __name__=='__main__':run(sys.argv[1])
