"""Benchmark wrapper; class names and labels remain outside the inference module."""
from pathlib import Path
import sys,json,hashlib,torch
from inference import PublicTextIndex
from coverage import coverage_order
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-coverage-query'
sys.path.insert(0,str(P/'contour-occupancy'))
import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 eval_classes=json.loads((P/'sketchy/classes.json').read_text())[split]
 data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 paths,ql,q=data.load('sketch',eval_classes);gpaths,gl,g=data.load('photo',eval_classes)
 q=q[:,0].cuda();g=g.cuda();del eval_classes
 db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 assert db['words']==pb['words'];words=db['words'];lookup={w:i for i,w in enumerate(words)}
 index=PublicTextIndex(g,db['bank'].cuda(),pb['bank'].cuda())
 public=json.loads((P/'words.json').read_text());reference_ids=torch.tensor([lookup[w] for w in public],device='cuda')
 order,coverage=coverage_order(index)
 (O/(split+'-coverage.json')).write_text(json.dumps(coverage,indent=2))
 configs=[('public601',None,reference_ids)]+[('cover'+str(m),None,order[:m]) for m in [16,32,64,128,256]]
 reports={};saved={'query_labels':ql,'gallery_labels':gl};checks={};vocabularies={}
 for label,size,ids in configs:
  method=index.configure(size,ids);pred=method.select(q)
  rows=torch.linspace(0,len(q)-1,64).long().cuda();solo=torch.cat([method.select(q[i:i+1]) for i in rows.tolist()])
  disagree=int((solo!=pred[rows]).sum());assert disagree==0
  checks[label]={'singleton_prediction_disagreements':disagree,'checked_queries':len(rows)}
  vocabularies[label]=[words[i] for i in method.indices.cpu().tolist()]
  for mode in ['raw','margin','soft']:
   table=method.table(mode);ap,pr,check=evaluate(pred,table,ql,gl,split,lambda ix,values:values[:,ix].T,data._retrieval_metrics)
   key=label+'_'+mode;saved[key+'_ap']=ap;saved[key+'_precision']=pr
   reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check}
   print(split,key,reports[key],flush=True);(O/(split+'-progress.json')).write_text(json.dumps(reports))
  del method,table;torch.cuda.empty_cache()
 torch.save(saved,O/(split+'.pt'));(O/(split+'-vocabularies.json')).write_text(json.dumps(vocabularies));(O/(split+'-checks.json')).write_text(json.dumps(checks))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'known_target_names':False,'query_independent':True,'instance_labels_in_scoring':False,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'training':False,'gradients':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
