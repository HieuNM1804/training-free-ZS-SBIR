from pathlib import Path
import hashlib,json,zipfile
import numpy as np
import torch
from scipy.stats import rankdata,binomtest
from statsmodels.stats.multitest import multipletests
O=Path('/kaggle/working/clip-rank/typographic-role-v1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(2);state=json.loads((O/'pipeline.json').read_text());assert state['phase']=='complete'
 p=Path('/proc')/str(state['pid'])/'stat';assert not p.exists() or p.read_text().split(') ',1)[1].split()[0]=='Z'
 raw=torch.load(O/'raw.pt',weights_only=True);evidence=torch.load(O/'evidence.pt',weights_only=True)
 summary=json.loads((O/'summary.json').read_text());assert sha(O/'raw.pt')==summary['raw_sha256']
 a=raw['object_text'].double().numpy();b=raw['literal_text'].double().numpy();checks={}
 rendered=raw['rendered'].double().numpy();preference=np.sum(rendered*(b-a),axis=1)
 assert int((preference>0).sum())==summary['synthetic']['literal_preferred']
 assert abs(float(preference.mean())-summary['synthetic']['mean_preference'])<1e-12
 nz=preference[preference!=0];assert abs(binomtest(int((nz>0).sum()),len(nz),.5).pvalue-summary['synthetic']['p'])<1e-12
 assert float(((rendered@b.T).argmax(1)==np.arange(len(rendered))).mean())==summary['synthetic']['literal_word_top1']
 compact={}
 for split,e in raw['splits'].items():
  x=e['features'].double().numpy();obj=x@a.T;lit=x@b.T;truth=e['truth'].numpy();covered=truth>=0
  saved=evidence[split];error=max(np.max(np.abs(obj-saved['object_score'].numpy())),np.max(np.abs(lit-saved['literal_score'].numpy())))
  assert error<1e-12;checks[split]=float(error)
  labels=e['labels'].numpy()[covered];target=truth[covered];obj=obj[covered];lit=lit[covered]
  ix=np.arange(len(target));winner=obj.argmax(1);wrong=winner!=target;pref=(lit-obj)[ix,winner]
  delta=np.rint(2*(rankdata(obj-lit,axis=1)[ix,target]-rankdata(obj,axis=1)[ix,target])).astype(np.int64)
  assert np.array_equal(delta,saved['rank_delta'].numpy())
  for row in [r for r in summary['results'] if r['split']==split]:
   values=[]
   for c in row['classes']:
    bad=(labels==c)&wrong;good=(labels==c)&~wrong
    value=pref[bad].mean()-pref[good].mean() if row['metric']=='wrong_literal_preference' else int(delta[bad].sum())/(int(bad.sum())*1200)
    values.append(value)
   v=np.asarray(values);assert np.max(np.abs(v-row['effects']))<1e-12
   nz=v[v!=0];p=binomtest(int((nz>0).sum()),len(nz),.5).pvalue if len(nz) else 1.
   assert abs(p-row['p_raw'])<1e-12
  compact[split]={k:v for k,v in saved.items() if k not in ['object_score','literal_score']}
 adjusted=multipletests([r['p_raw'] for r in summary['results']],method='holm')[1]
 assert max(abs(float(p)-r['p_holm']) for p,r in zip(adjusted,summary['results']))<1e-12
 summary['verified']=checks
 (O/'summary.json').write_text(json.dumps(summary,indent=2));torch.save(compact,O/'compact.pt')
 print('VERIFIED',json.dumps(summary),flush=True)
 for row in json.loads((O/'stimuli.json').read_text())['images']:
  assert sha(O/'stimuli'/(str(row['index'])+'.png'))==row['sha256']
 source=Path(state['source'])
 files=list(O.glob('*.json'))+list(O.glob('*.log'))+[O/'compact.pt']+[p for folder in O.glob('source-*') for p in folder.rglob('*') if p.is_file() and '__pycache__' not in str(p)]
 archive=O/'evidence.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,str(p.relative_to(O)))
  z.writestr('manifest.json',json.dumps({str(p.relative_to(O)):sha(p) for p in files},indent=2))
 print('ARCHIVE',sha(archive),archive.stat().st_size,flush=True)
if __name__=='__main__':main()
