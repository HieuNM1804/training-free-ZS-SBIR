from pathlib import Path
import hashlib,json,zipfile
import numpy as np
import torch
from scipy.stats import rankdata,binomtest
from statsmodels.stats.multitest import multipletests
O=Path('/kaggle/working/clip-rank/head-concept-stability-v1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(2);state=json.loads((O/'pipeline.json').read_text());assert state['phase']=='complete'
 proc=Path('/proc')/str(state['pid'])/'stat';assert not proc.exists() or proc.read_text().split(') ',1)[1].split()[0]=='Z'
 raw=torch.load(O/'raw.pt',weights_only=True);reports=json.loads((O/'results.json').read_text());errors={};outcomes={};compact={}
 for split,e in raw.items():
  z=e['logits'].numpy();reconstructed=np.empty((1024,601))
  for concept in range(601):
   other=np.maximum(np.max(z[:,:,:concept],axis=2) if concept else -np.inf,np.max(z[:,:,concept+1:],axis=2) if concept<600 else -np.inf)
   reconstructed[:,concept]=np.min(z[:,:,concept]-other,axis=0)
  error=float(np.max(np.abs(reconstructed-e['stable'].numpy())));assert error==0
  truth=e['truth'].numpy();covered=truth>=0;target=truth[covered];labels=e['labels'].numpy()[covered]
  a=z[0,covered];b=reconstructed[covered];ix=np.arange(len(target));wrong=a.argmax(1)!=target
  rank_delta=np.rint(2*(rankdata(b,axis=1)[ix,target]-rankdata(a,axis=1)[ix,target])).astype(np.int64)
  gain=rank_delta/1200
  assert np.max(np.abs(gain-e['change'].numpy()))<1e-14
  matched=[]
  for i,t in enumerate(target):
   candidates=[j for j in range(601) if j!=t and j!=int(a[i].argmax())]
   matched.append(min(candidates,key=lambda j:(abs(a[i,j]-a[i,t]),j)))
  assert matched==e['matched'].tolist()
  margin=b[ix,target]-b[ix,matched];win=(margin>0).astype(float)+.5*(margin==0)-.5
  for metric,numerator,denominator in [('percentile_gain',rank_delta,1200),('matched_win',np.rint(2*win).astype(np.int64),2)]:
   means=np.array([int(numerator[wrong&(labels==c)].sum())/(int(np.count_nonzero(wrong&(labels==c)))*denominator) for c in np.unique(labels[wrong])])
   row=next(r for r in reports if r['split']==split and r['metric']==metric)
   assert np.max(np.abs(means-row['class_effects']))<1e-14
   nonzero=means[means!=0];p=binomtest(int((nonzero>0).sum()),len(nonzero),.5).pvalue if len(nonzero) else 1.
   assert abs(p-row['p_raw'])<1e-14
  outcomes[split]=dict(covered=len(target),native_wrong=int(wrong.sum()),native_correct_harmed=int(((~wrong)&(b.argmax(1)!=target)).sum()),native_wrong_repaired=int((wrong&(b.argmax(1)==target)).sum()))
  compact[split]={k:v for k,v in e.items() if k not in ['logits','stable']};errors[split]=error
 adjusted=multipletests([r['p_raw'] for r in reports],method='holm')[1]
 assert max(abs(float(p)-r['p_holm']) for p,r in zip(adjusted,reports))<1e-14
 summary=dict(id='head-concept-stability-v1',results=reports,outcomes=outcomes,verified=errors,hypothesis_supported=all(r['class_macro']>0 and r['p_holm']<.05 for r in reports),raw_sha256=sha(O/'raw.pt'),diagnostic_only=True,deployable=False,full_benchmark=False)
 (O/'summary.json').write_text(json.dumps(summary,indent=2));torch.save(compact,O/'compact.pt');print('SUMMARY',json.dumps(summary),flush=True)
 source=Path(state['source'])
 files=list(O.glob('*.json'))+list(O.glob('*.log'))+[O/'compact.pt']+[p for p in source.rglob('*') if p.is_file() and '__pycache__' not in str(p)]
 archive=O/'evidence.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,str(p.relative_to(O)))
  z.writestr('manifest.json',json.dumps({str(p.relative_to(O)):sha(p) for p in files},indent=2))
 print('ARCHIVE',sha(archive),archive.stat().st_size,flush=True)
if __name__=='__main__':main()
