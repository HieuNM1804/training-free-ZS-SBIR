from pathlib import Path
import hashlib,json,zipfile
import numpy as np
import torch
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests
P=Path('/kaggle/working/clip-rank');O=P/'native-patch-mixing-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(2)
 saved=torch.load(O/'evidence.pt',weights_only=True);rows=json.loads((O/'results.json').read_text())
 errors={'effects':0.,'p_raw':0.,'p_holm':0.};probabilities=[]
 for row in rows:
  split=row['cohort'].replace('_siblings','');e=saved[split]
  labels=e['labels'].numpy();correct=e['correct'].numpy();covered=e['covered'].numpy()
  a=e['arrays'][row['metric']].numpy()[:,row['layer']];pairs=e['cohorts'][row['cohort']]
  values=[]
  for c in row['classes']:
   if pairs is None:
    value=a[(labels==c)&covered&~correct].mean()-a[(labels==c)&covered&correct].mean()
   else:
    pair=pairs.numpy();selected=labels[pair[:,1]]==c
    value=(a[pair[selected,2]]-a[pair[selected,1]]).mean()
   values.append(value)
  v=np.asarray(values);errors['effects']=max(errors['effects'],float(np.max(np.abs(v-row['effects']))))
  n=np.count_nonzero(v);k=np.count_nonzero(v>0)
  p=binomtest(k,n,.5).pvalue if n else 1.
  probabilities.append(p);errors['p_raw']=max(errors['p_raw'],abs(p-row['p_raw']))
 order=np.argsort(probabilities);adjusted=np.maximum.accumulate(np.minimum(1.,np.asarray(probabilities)[order]*np.arange(120,0,-1)))
 for rank,index in enumerate(order):errors['p_holm']=max(errors['p_holm'],abs(adjusted[rank]-rows[index]['p_holm']))
 statsmodels_adjusted=multipletests(probabilities,alpha=.05,method='holm')[1]
 errors['statsmodels_holm']=max(abs(float(v)-r['p_holm']) for v,r in zip(statsmodels_adjusted,rows))
 assert max(errors.values())<1e-12,errors
 significant=[r for r in rows if r['p_holm']<.05]
 full=['sketchy_1','sketchy_2','tuberlin'];favorable=lambda r:r['mean']*(1 if r['metric']=='pair_cosine' else -1)>0
 layers=[l for l in range(12) if sum(r['layer']==l and r['cohort'] in full and favorable(r) for r in significant)==6]
 opposite=[r for r in significant if r['cohort'].endswith('_siblings') and not favorable(r)]
 summary=dict(id='native-patch-mixing-v1',verified=errors,tests=120,significant=significant,common_layers=layers,opposite_sibling=opposite,gate_passed=bool(layers) and not opposite,diagnostic_only=True,deployable=False,full_benchmark=False)
 (O/'summary.json').write_text(json.dumps(summary,indent=2));print('SUMMARY',json.dumps(summary),flush=True)
 files=[p for p in O.rglob('*') if p.is_file() and p.suffix in ['.py','.json','.pt','.log'] and '__pycache__' not in str(p)]
 with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,str(p.relative_to(O)))
  z.writestr('manifest.json',json.dumps({str(p.relative_to(O)):sha(p) for p in files}))
 print('ARCHIVE',sha(O/'evidence.zip'),(O/'evidence.zip').stat().st_size,flush=True)
if __name__=='__main__':main()
