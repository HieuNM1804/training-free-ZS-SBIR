from pathlib import Path
import sys,json,torch,hashlib
from inference import PublicTextIndex
from coverage_scale import coverage_order
from calibration import transport_bias
from word_evaluation import evaluate_words
P=Path('/kaggle/working/clip-rank');O=P/'public-gloss-query'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 paths,ql,q=data.load('sketch',ec);gpaths,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 index=PublicTextIndex(g,db['bank'].cuda(),pb['bank'].cuda());order,cov=coverage_order(index,temperature_scale=70.)
 reports={};saved={'query_labels':ql,'gallery_labels':gl};checks={}
 line=torch.load(P/'public-coverage-prompts/line-bank.pt',weights_only=True)
 gd=torch.load(O/'drawing-bank.pt',weights_only=True);gp=torch.load(O/'photo-bank.pt',weights_only=True)
 assert gd['words']==gp['words']==db['words']==line['words']
 for role,source_cpu,target_cpu in [('name_name',line['bank'],pb['bank']),('gloss_name',gd['bank'],pb['bank']),('name_gloss',line['bank'],gp['bank']),('gloss_gloss',gd['bank'],gp['bank'])]:
  source=source_cpu.cuda();target=target_cpu.cuda()
  for m in [24,32,48,64,96,128]:
   method=index.configure(indices=order[:m]);method.source=source[method.indices];method.scores=g@target[method.indices].T
   score=q@method.source.T;bias,diagnostic=transport_bias(method.scores,.05)
   table=method.table('soft');rows=torch.linspace(0,len(q)-1,64).long().cuda()
   solo=torch.cat([q[i:i+1]@method.source.T for i in rows.tolist()])
   for strength in [0.,.5]:
    pred=(score+strength*bias).argmax(1);single=(solo+strength*bias).argmax(1);assert torch.equal(single,pred[rows])
    ap,pr,check=evaluate_words(pred,table,ql,gl,split,data._retrieval_metrics)
    key=role+'_m'+str(m)+'_bias'+str(strength)
    saved[key+'_ap']=ap;saved[key+'_precision']=pr;reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check}
    checks[key]={'singleton_prediction_disagreements':0,'gallery_bias':bias.cpu().tolist(),'solver':diagnostic}
   (O/(split+'-progress.json')).write_text(json.dumps(reports));print(split,role,m,'best',max((v['mAP'],k) for k,v in reports.items()),flush=True)
 torch.save(saved,O/(split+'.pt'));(O/(split+'-checks.json')).write_text(json.dumps(checks))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'known_target_names':False,'query_independent':True,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
