from pathlib import Path
import sys,json,hashlib,numpy as np,torch,zipfile
P=Path('/kaggle/working/clip-rank');O=P/'text-concept-map'
sys.path.insert(0,str(O));from retrieval import retrieve,posterior
assert (O/'complete.json').exists()
reports={};torch.set_num_threads(1)
for split in ['sketchy_1','sketchy_2','tuberlin']:
 old=torch.load(P/'semantic-shared-evidence'/(split+'.pt'),weights_only=True);base=torch.load(P/'reference-original-baseline'/(split+'.pt'),weights_only=True)
 rows={};saved={}
 for vocab,rule,key in [('closed','map','closed_max_product'),('closed','marginal','closed_dot'),('original','marginal','original_dot')]:
  stem=split+'-'+vocab+'-'+rule;x=torch.load(O/(stem+'.pt'),weights_only=True);j=json.loads((O/(stem+'.json')).read_text())
  assert torch.equal(x['query_labels'],base['query_labels']) and torch.equal(x['gallery_labels'],base['gallery_labels'])
  err=float((x['ap']-old[key+'_ap']).abs().max());assert err<2e-6
  j['replay_ap_max_error']=err;rows[vocab+'_'+rule]=j;saved[vocab+'_'+rule]=x
 y=base['query_labels'].numpy();cs=np.unique(y);n=np.array([(y==c).sum() for c in cs]);ix=np.random.default_rng(42).integers(len(cs),size=(2000,len(cs)))
 for name,control in [('vs_baseline',base['ap']),('vs_matched_dot',saved['closed_marginal']['ap'])]:
  delta=(saved['closed_map']['ap']-control).double().numpy();sm=np.array([delta[y==c].sum() for c in cs]);draws=100*sm[ix].sum(1)/n[ix].sum(1)
  rows[name]={'delta':float(delta.mean()*100),'ci95':np.quantile(draws,[.025,.975]).tolist()}
 reports[split]=rows
rng=np.random.default_rng(42);aa=rng.normal(size=(7,25));bb=rng.normal(size=(13,25));aa=np.exp(aa-aa.max(1,keepdims=True));bb=np.exp(bb-bb.max(1,keepdims=True));aa/=aa.sum(1,keepdims=True);bb/=bb.sum(1,keepdims=True)
expected=np.array([[max(aa[i,c]*bb[j,c] for c in range(25)) for j in range(13)] for i in range(7)])
actual=retrieve(torch.from_numpy(aa),torch.from_numpy(bb)).numpy();error=float(np.abs(expected-actual).max());assert error<1e-12
enc=json.loads((O/'encode.json').read_text());assert enc['parameter_hash']=='0a3e740da052f17eecc5516b852a053d5debb58d34b2b3ad95015d836c36bfa0'
result={'reports':reports,'independent_map_score_max_error':error,'parameter_hash':enc['parameter_hash'],'source_hashes':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.py')},'banks_sha256':hashlib.sha256((O/'banks.pt').read_bytes()).hexdigest()}
(O/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in O.iterdir():
  if f.suffix in ['.py','.pt','.json','.log']:z.write(f,f.name)
raw=(O/'evidence.zip').read_bytes();print('EXPORT',json.dumps({'bytes':len(raw),'chunks':(len(raw)+119999)//120000,'sha256':hashlib.sha256(raw).hexdigest()}))
