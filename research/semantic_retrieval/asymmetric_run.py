from pathlib import Path
import sys,json,time,hashlib
import torch
import torch.nn.functional as F
P=Path('/kaggle/working/clip-rank');O=P/'semantic-prompt-asymmetric'
sys.path.insert(0,str(P/'contour-occupancy'))
import data
@torch.inference_mode()
def main(split):
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 classes=json.loads((P/'sketchy/classes.json').read_text())[split];data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
 paths,ql,q=data.load('sketch',classes);gps,gl,g=data.load('photo',classes);q=q[:,0].cuda();g=g.cuda()
 d=torch.load(P/'drawing.pt',weights_only=True).cuda();p=torch.load(P/'photo.pt',weights_only=True).cuda()
 a=(100*q@d.T).softmax(-1);b=(100*g@p.T).softmax(-1)
 banks=torch.load(P/'semantic-prompt-retrieval/banks.pt',weights_only=True)
 def posterior(features,bank):return (100*features@bank.cuda().T).softmax(-1)
 da=banks['drawing'];pa=banks['photo'];nt=banks['neutral']
 qa=torch.stack([posterior(q,z) for z in da]);gb=torch.stack([posterior(g,z) for z in pa])
 qn=torch.stack([posterior(q,z) for z in nt]);gn=torch.stack([posterior(g,z) for z in nt])
 meanq=qa.mean(0);meang=gb.mean(0)
 # Marginalize lexical template, versus require agreement across template observations.
 prodq=qa.clamp_min(1e-30).log().mean(0).softmax(-1);prodg=gb.clamp_min(1e-30).log().mean(0).softmax(-1)
 # Independent semantic observations evaluated with domain-specific and shared-neutral templates.
 jointq=F.normalize(torch.cat((meanq.sqrt(),qn.mean(0).sqrt()),1),dim=1)
 jointg=F.normalize(torch.cat((meang.sqrt(),gn.mean(0).sqrt()),1),dim=1)
 methods={'dot':(a,b)}
 # Fixed factorial: geometric prompt consensus and asymmetric query temperature.
 for label,db,pb in [('domain',da,pa),('drawing_shared',da,da),('neutral',nt,nt)]:
  qscore=torch.stack([q@z.cuda().T for z in db]).mean(0)
  gscore=torch.stack([g@z.cuda().T for z in pb]).mean(0)
  for scale in [25,50,75,100]:methods[label+'_q'+str(scale)]=((scale*qscore).softmax(-1),(100*gscore).softmax(-1))
 ref=torch.load(P/'original-only-baseline'/(split+'.pt'),weights_only=True);assert torch.equal(ql,ref['query_labels']) and torch.equal(gl,ref['gallery_labels'])
 saved={};reports={};cut=200 if split=='sketchy_2' else len(g);pk=200 if split=='sketchy_2' else 100
 levels=torch.linspace(.75,-.75,cut);ordered=torch.stack((levels,(1-levels.square()).sqrt()),1);unit=torch.tensor([[1.,0.]])
 for name,(x,y) in methods.items():
  start=time.time();aps=[];ps=[];err=0.
  for lo in range(0,len(x),128):
   rank=(x[lo:lo+128]@y.T).argsort(1,descending=True)[:,:cut].cpu();hit=(gl[rank]==ql[lo:lo+len(rank),None]).float()
   ap=(hit.cumsum(1)/torch.arange(1,cut+1)*hit).sum(1)/hit.sum(1).clamp_min(1);pr=hit[:,:pk].mean(1)
   ca,cp,_,_=data._retrieval_metrics(unit,ordered,ql[lo:lo+1],gl[rank[0]],split);err=max(err,abs(float(ca)-float(ap[0])),abs(float(cp)-float(pr[0])))
   aps.append(ap);ps.append(pr)
  ap=torch.cat(aps);pr=torch.cat(ps);assert err<2e-6
  if name=='dot':assert float((ap-ref['ap']).abs().max())<2e-6
  saved[name+'_ap']=ap;saved[name+'_precision']=pr
  reports[name]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),'delta_baseline':float((ap-ref['ap']).mean()*100),'canonical_max_error':err,'seconds':time.time()-start}
  print(split,name,json.dumps(reports[name]),flush=True)
  (O/(split+'-progress.json')).write_text(json.dumps(reports,indent=2))
 torch.save({'query_labels':ql,'gallery_labels':gl,**saved},O/(split+'.pt'))
 (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),'reports':reports,'vocabulary':601,'views':'original','training':False,'gradients':False,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
 for split in sys.argv[1:]:main(split)
