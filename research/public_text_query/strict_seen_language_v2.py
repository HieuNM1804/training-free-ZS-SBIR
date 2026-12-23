"""Choose one source and one target sentence on seen development classes only."""
from pathlib import Path
import sys,json,torch
from text_encoder import FrozenTextEncoder
from lean_projection import project
P=Path('/kaggle/working/clip-rank');O=P/'strict-seen-language-v2'
SOURCES=['a sketch of a {}.','a drawing of a {}.','a line drawing of a {}.','a rough sketch of a {}.','a hand drawn picture of a {}.','a black and white sketch of a {}.']
TARGETS=['a photo of a {}.','a photograph of a {}.','a picture of a {}.','a close-up photo of a {}.']
@torch.inference_mode()
def run(dataset):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 root=P/'strict-seen-development-v2'/dataset
 qdata=torch.load(root/'sketch.pt',weights_only=True);gdata=torch.load(root/'photo.pt',weights_only=True)
 q=qdata['features'].cuda();g=gdata['features'].cuda();ql=qdata['labels'];gl=gdata['labels']
 words=json.loads((P/'words.json').read_text());encoder=FrozenTextEncoder()
 sources=[project(q,encoder.encode([t.format(w) for w in words]).double()) for t in SOURCES]
 targets=[(100*project(g,encoder.encode([t.format(w) for w in words]).double())).log_softmax(1) for t in TARGETS]
 reports={};saved={};rank=torch.arange(1,len(g)+1)
 for si,qs in enumerate(sources):
  for ti,table in enumerate(targets):
   key=f'source{si}_target{ti}';aps=[]
   for lo in range(0,len(q),16):
    score=(table[None,:,:]+100*qs[lo:lo+16,None,:]).amax(2)
    order=score.argsort(1,descending=True).cpu();hits=(gl[order]==ql[lo:lo+len(order),None]).float()
    aps.append((hits.cumsum(1)/rank*hits).sum(1)/hits.sum(1).clamp_min(1))
   ap=torch.cat(aps);macro=torch.stack([ap[ql==c].mean() for c in ql.unique()]).mean()
   reports[key]={'micro_mAP':float(ap.mean()*100),'macro_mAP':float(macro*100),'source_prompt':SOURCES[si],'target_prompt':TARGETS[ti]}
   saved[key]=ap;print(dataset,key,reports[key],flush=True)
   (O/(dataset+'-progress.json')).write_text(json.dumps(reports))
 encoder.verify();torch.save(saved,O/(dataset+'.pt'))
 (O/(dataset+'.json')).write_text(json.dumps({'dataset':dataset,'queries':len(q),'gallery':len(g),'reports':reports,'development_only':True},indent=2))
if __name__=='__main__':run(sys.argv[1])
