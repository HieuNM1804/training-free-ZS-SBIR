from pathlib import Path
import sys,json,torch,hashlib
from inference import PublicTextIndex
from coverage_scale import coverage_order
from calibration import transport_bias
from evaluation import evaluate
from hypotheses import maximum_text_evidence
P=Path('/kaggle/working/clip-rank');O=P/'public-gallery-hypotheses'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 paths,ql,q=data.load('sketch',ec);gpaths,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 index=PublicTextIndex(g,db['bank'].cuda(),pb['bank'].cuda());order,cov=coverage_order(index,temperature_scale=70.)
 reports={};saved={'query_labels':ql,'gallery_labels':gl};checks={}
 for role in ['drawing','line']:
  bank=db if role=='drawing' else torch.load(P/'public-coverage-prompts'/(role+'-bank.pt'),weights_only=True)
  assert bank['words']==db['words'];source=bank['bank'].cuda()
  for m in [24,32,64]:
   method=index.configure(indices=order[:m]);method.source=source[method.indices]
   score=q@method.source.T;bias,diagnostic=transport_bias(method.scores,.05)
   table=method.table('soft');rows=torch.linspace(0,len(q)-1,64).long().cuda()
   solo=torch.cat([q[i:i+1]@method.source.T for i in rows.tolist()])
   for strength in [0.,.5]:
    pred=(score+strength*bias).argmax(1);single=(solo+strength*bias).argmax(1);assert torch.equal(single,pred[rows])
    for gallery_strength in [0.,.5,1.]:
     table=(100*(method.scores+gallery_strength*bias)).log_softmax(1)
     for k in [4]:
      for prior in [.5,2.]:
       scorer=lambda aa,bb:maximum_text_evidence(aa,bb,k,prior)
       ap,pr,check=evaluate(score+strength*bias,table,ql,gl,split,scorer,data._retrieval_metrics)
       key='gallery'+str(gallery_strength)+'_'+role+'_m'+str(m)+'_bias'+str(strength)+'_k'+str(k)+'_prior'+str(prior)
       saved[key+'_ap']=ap;saved[key+'_precision']=pr;reports[key]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),**check}
       checks[key]={'singleton_prediction_disagreements':0,'gallery_bias':bias.cpu().tolist(),'solver':diagnostic}

   (O/(split+'-progress.json')).write_text(json.dumps(reports));print(split,role,m,'best',max((v['mAP'],k) for k,v in reports.items()),flush=True)
 torch.save(saved,O/(split+'.pt'));(O/(split+'-checks.json')).write_text(json.dumps(checks))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'known_target_names':False,'query_independent':True,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
