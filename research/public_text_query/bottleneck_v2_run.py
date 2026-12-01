from pathlib import Path
import sys,json,torch
from build_public_method import build_public_method
from best_audit_run import CONFIGS
from text_encoder import FrozenTextEncoder
P=Path('/kaggle/working/clip-rank');O=P/'public-bottleneck-v2'
sys.path.insert(0,str(P/'contour-occupancy'));import data
@torch.inference_mode()
def run(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 ec=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
 q=q[:,0].cuda();g=g.cuda();db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True);pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
 enc=FrozenTextEncoder();settings=json.loads((O/'best_settings.json').read_text())[split];method=build_public_method(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),enc,settings['method'],settings['vocabulary']['mode'],settings['vocabulary']['partition_mode']);core=method.retrieval
 while not hasattr(core,'index'):core=core.retrieval
 index=core.index
 scores=index.project(q);cut=200 if split=='sketchy_2' else len(g)
 order=index.photo_evidence.T.argsort(1,descending=True)[:,:cut].cpu();classes=ql.unique();aps=[]
 for cls in classes:
  hit=(gl[order]==cls).float();aps.append((hit.cumsum(1)/torch.arange(1,cut+1)*hit).sum(1)/hit.sum(1).clamp_min(1))
 aps=torch.stack(aps,1);cls=torch.searchsorted(classes,ql);oracle=aps.argmax(0);chosen=scores.argmax(1).cpu();candidate_order=scores.argsort(1,descending=True).cpu()
 actual=torch.load(P/'public-release-replay-v9'/(split+'.pt'),weights_only=True)['ap'];records=[]
 for i,c in enumerate(classes):
  mask=ql==c;records.append({'class_id':int(c),'queries':int(mask.sum()),'actual_mAP':float(actual[mask].mean()*100),'best_single_word_AP':float(aps[:,i].max()*100),'best_public_word':index.words[int(oracle[i])],'best_word_top1_rate':float((chosen[mask]==oracle[i]).float().mean()*100)})
 report={'split':split,'queries':len(q),'gallery':len(g),'diagnostic_only':True,'uses_labels_after_frozen_inference':True,'actual_mAP':float(actual.mean()*100),'single_word_potential_mAP':float(aps.max(0).values[cls].mean()*100),'topk_potential':{str(k):float(aps[candidate_order[:,:k],cls[:,None]].amax(1).mean()*100) for k in [1,2,4,8,16]},'classes':records}
 enc.verify();(O/(split+'.json')).write_text(json.dumps(report,indent=2));torch.save({'word_class_ap':aps,'query_scores':scores.cpu(),'query_class_indices':cls,'words':index.words},O/(split+'.pt'))
 print('DIAGNOSTIC',report,flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:run(s)