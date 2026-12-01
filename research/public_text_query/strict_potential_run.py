"""Label-assisted error diagnosis after public text banks are fixed."""
from pathlib import Path
from types import SimpleNamespace
import sys,json,torch
from text_encoder import FrozenTextEncoder
from strict_text_index import FixedTextQuery
from text_potential import diagnose
P=Path('/kaggle/working/clip-rank');O=P/'strict-text-potential-v1'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 words=json.loads((P/'words.json').read_text());encoder=FrozenTextEncoder()
 source=encoder.encode(['a sketch of a '+w+'.' for w in words])
 target=encoder.encode(['a photo of a '+w+'.' for w in words])
 model=FixedTextQuery(source,target)
 ec=json.loads((P/'sketchy/classes.json').read_text())[split]
 data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();table=model.encode_photos(g)
 state={'source':model.source,'bias':torch.zeros(len(words),device='cuda'),'photo':table,'descriptors':None,'tree':None,'hypotheses':16}
 report,arrays=diagnose(SimpleNamespace(state=state),q,ql,gl,200 if split=='sketchy_2' else len(g))
 report.update(split=split,queries=len(q),gallery=len(g),never_eligible_method=True)
 encoder.verify();torch.save(arrays,O/(split+'.pt'))
 (O/(split+'.json')).write_text(json.dumps(report,indent=2))
 print({k:v for k,v in report.items() if k!='classes'},flush=True)
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
