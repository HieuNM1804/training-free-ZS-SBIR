"""Public vocabulary comparisons on a fixed seen-only pilot."""
from pathlib import Path
import sys,json,torch,unicodedata
from text_encoder import FrozenTextEncoder
from lean_projection import project
from lexical_filter import public_lexical_indices
P=Path('/kaggle/working/clip-rank');O=P/'strict-seen-wide-v1'
@torch.inference_mode()
def run(dataset):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 root=P/'strict-seen-development'/dataset
 qd=torch.load(root/'sketch.pt',weights_only=True);gd=torch.load(root/'photo.pt',weights_only=True)
 qi=torch.cat([(qd['labels']==c).nonzero().flatten()[:8] for c in qd['labels'].unique()]);gi=torch.cat([(gd['labels']==c).nonzero().flatten()[:32] for c in gd['labels'].unique()])
 q=qd['features'][qi].cuda();g=gd['features'][gi].cuda();ql=qd['labels'][qi];gl=gd['labels'][gi]
 base=json.loads((P/'words.json').read_text());extra=json.loads((O/'public_openimages_all.json').read_text())
 clean=[' '.join(unicodedata.normalize('NFKC',w).lower().split()) for w in extra]
 words=list(dict.fromkeys(base+[w for w in clean if w.isascii() and 2<=len(w)<=64]))
 enc=FrozenTextEncoder();cfg=json.loads((P/'strict-seen-language-v1/selected.json').read_text())
 source=enc.encode([cfg['source_prompt'].format(w) for w in words]);target=enc.encode([cfg['target_prompt'].format(w) for w in words])
 qs=project(q,source.double());gs=project(g,target.double());reports={};arrays={}
 for name,indices in [('public601',list(range(601))),('public_nouns',public_lexical_indices(words,'nouns')),('public_physical',public_lexical_indices(words,'physical'))]:
  ix=torch.tensor(indices,device='cuda');qbank=100*qs[:,ix];table=(100*gs[:,ix]).log_softmax(1);aps=[]
  for lo in range(0,len(q),16):
   score=q.new_full((len(qbank[lo:lo+16]),len(g)),-torch.inf)
   for c in range(0,len(ix),128):
    values=(table[None,:,c:c+128]+qbank[lo:lo+16,None,c:c+128]).amax(2)
    score=torch.maximum(score,values)
   order=score.argsort(1,descending=True).cpu();hits=(gl[order]==ql[lo:lo+len(order),None]).float()
   aps.append((hits.cumsum(1)/torch.arange(1,len(g)+1)*hits).sum(1)/hits.sum(1).clamp_min(1))
  ap=torch.cat(aps);arrays[name]=ap;reports[name]={'macro_mAP':float(torch.stack([ap[ql==c].mean() for c in ql.unique()]).mean()*100),'public_words':len(ix)}
  print(dataset,name,reports[name],flush=True)
 enc.verify();torch.save(arrays,O/(dataset+'.pt'))
 (O/(dataset+'.json')).write_text(json.dumps({'dataset':dataset,'reports':reports,'development_pilot_only':True,'queries':len(q),'gallery':len(g)},indent=2))
if __name__=='__main__':run(sys.argv[1])
