"""Full original sketch evaluation of a frozen MaskCLIP-inspired readout."""
from pathlib import Path
import sys,json,torch,time
from torch.utils.data import DataLoader
from maskclip_reader import MaskClipReader
from lean_index import LeanPublicIndex
from text_encoder import FrozenTextEncoder,digest
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-maskclip-v22'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'register-mechanism-audit')]
import data
from dataset import Images
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split]
 data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 paths,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 encoder=FrozenTextEncoder();reader=MaskClipReader(encoder.model)
 features={m:[] for m in ['native','maskclip_all','maskclip_ink']};error=0.;single=0.;started=time.time()
 loader=DataLoader(Images(paths),batch_size=128,shuffle=False,num_workers=2,pin_memory=True)
 for step,pixels in enumerate(loader):
  pixels=pixels.cuda(non_blocking=True);values=reader(pixels)
  for mode,value in values.items():features[mode].append(value.cpu())
  error=max(error,float((values['native'].cpu()-q[step*128:step*128+len(pixels),0]).abs().max()))
  if step==0:
   independent=[reader(pixels[i:i+1]) for i in range(8)]
   for mode in features:single=max(single,float((torch.cat([x[mode] for x in independent])-values[mode][:8]).abs().max()))
  if step%20==0:print('ENCODING',split,step,len(loader),'cache_error',error,flush=True)
 assert error<3e-5 and single<3e-5
 reader.close();index=LeanPublicIndex.load(P/'public-lean-index-v22'/(split+'-index.pt'))
 reference=torch.load(P/'public-release-replay-v22'/(split+'.pt'),weights_only=True)['ap']
 reports={};saved={};encoding=time.time()-started
 for mode,parts in features.items():
  z=torch.cat(parts).cuda()
  ap,pr,check=evaluate(z,g.cuda(),ql,gl,split,lambda a,b:index.score(a),data._retrieval_metrics)
  reports[mode]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'delta_mAP':float((ap-reference).mean()*100),**check}
  if mode=='native':assert abs(reports[mode]['delta_mAP'])<.001
  saved[mode+'_ap']=ap;saved[mode+'_precision']=pr
  print(split,mode,reports[mode],flush=True)
 encoder.verify();torch.save(saved,O/(split+'.pt'))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'parameter_hash':digest(encoder.model),'encoding_seconds':encoding,'cache_error':error,'singleton_feature_error':single,'target_labels_in_inference':False,'image_augmentation':False,'training':False,'gradients':False},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:run(split)
