from pathlib import Path
import sys,json,torch,hashlib
from inference import PublicTextIndex
from coverage import coverage_order
from word_evaluation import evaluate_words
P=Path('/kaggle/working/clip-rank');O=P/'public-coverage-prompts'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 paths,ql,q=data.load('sketch',ec);gpaths,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 index=PublicTextIndex(g,db['bank'].cuda(),pb['bank'].cuda());order,cov=coverage_order(index)
 reports={};saved={'query_labels':ql,'gallery_labels':gl};checks={}
 for role in ['drawing','line','bw']:
  bank=db if role=='drawing' else torch.load(O/(role+'-bank.pt'),weights_only=True)
  assert bank['words']==db['words'];source=bank['bank'].cuda()
  for m in [24,32,48,64,96,128]:
   method=index.configure(indices=order[:m]);method.source=source[method.indices];pred=method.select(q)
   rows=torch.linspace(0,len(q)-1,64).long().cuda();solo=torch.cat([method.select(q[i:i+1]) for i in rows.tolist()]);assert torch.equal(solo,pred[rows])
   checks[role+str(m)]={'singleton_disagreements':0}
   for mode in ['raw','margin','soft']:
    table=method.table(mode);ap,pr,check=evaluate_words(pred,table,ql,gl,split,data._retrieval_metrics);key=role+'_m'+str(m)+'_'+mode
    saved[key+'_ap']=ap;saved[key+'_precision']=pr;reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check}
    if role=='drawing' and m in [32,64,128]:
     old=torch.load(P/'public-coverage-query'/(split+'.pt'),weights_only=True);error=float((ap-old['cover'+str(m)+'_'+mode+'_ap']).abs().max());assert error<2e-6;reports[key]['full_expansion_error']=error
   (O/(split+'-progress.json')).write_text(json.dumps(reports));print(split,role,m,'best',max((v['mAP'],k) for k,v in reports.items()),flush=True)
 torch.save(saved,O/(split+'.pt'));(O/(split+'-checks.json')).write_text(json.dumps(checks))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'known_target_names':False,'query_independent':True,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
