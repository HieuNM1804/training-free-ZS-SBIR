from pathlib import Path
import sys,json,hashlib,torch
from text_encoder import FrozenTextEncoder,digest
from strict_text_index import FixedTextQuery
from strict_lexical_coverage import select_text_cover
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'strict-lexical-cover-v1'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 words=json.loads((P/'words.json').read_text());assert len(words)==601
 encoder=FrozenTextEncoder()
 source=encoder.encode(['a sketch of a '+w+'.' for w in words])
 target=encoder.encode(['a photo of a '+w+'.' for w in words])
 ids,metadata=select_text_cover(source,target)
 (O/(split+'-lexicon.json')).write_text(json.dumps({'words':[words[i] for i in ids.cpu().tolist()],'metadata':metadata}))
 model=FixedTextQuery(source[ids],target[ids])
 ec=json.loads((P/'sketchy/classes.json').read_text())[split]
 data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 assert (data.CACHE/'strict-cache-complete.json').exists()
 _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();table=model.encode_photos(g)
 ix=torch.linspace(0,len(g)-1,61).long().cuda();sample=q[:32]
 assert torch.equal(table[ix],model.encode_photos(g[ix]))
 assert torch.equal(table[ix],model.encode_photos(g[ix].flip(0)).flip(0))
 assert torch.equal(table[ix],model.encode_photos(torch.cat([g[ix],g[:9]]))[:len(ix)])
 reports={};arrays={}
 for key,k in [('primary_k16',16),('ablation_k1',1)]:
  scores=model.score(sample,table,k)
  assert torch.equal(scores,torch.cat([model.score(sample[i:i+1],table,k) for i in range(len(sample))]))
  assert torch.equal(scores,model.score(sample.flip(0),table,k).flip(0))
  assert torch.equal(scores[:,ix],model.score(sample,model.encode_photos(g[ix]),k))
  ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:model.score(a,table,k),data._retrieval_metrics)
  arrays[key+'_ap']=ap;arrays[key+'_precision']=pr
  reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check}
  print(split,key,reports[key],flush=True)
  (O/(split+'-progress.json')).write_text(json.dumps(reports))
 encoder.verify();torch.save(arrays,O/(split+'.pt'))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'vocabulary_sha256':hashlib.sha256((P/'words.json').read_bytes()).hexdigest(),'parameter_hash':digest(encoder.model),'gallery_subset_insertion_order_exact':True,'query_independence_exact':True,'gallery_statistics_used':False,'unseen_tuning':False,'prior_benchmark_exposure':True},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
