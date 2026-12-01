from pathlib import Path
import sys,json,hashlib,numpy as np,torch,zipfile
P=Path('/kaggle/working/clip-rank');O=P/'text-context-consensus'
sys.path.insert(0,str(O));from retrieval import semantic_consensus
assert (O/'complete.json').exists()
reports={};torch.set_num_threads(1)
for split in ['sketchy_1','sketchy_2','tuberlin']:
 old=torch.load(P/'semantic-consensus-agreement'/(split+'.pt'),weights_only=True)
 base=torch.load(P/'reference-original-baseline'/(split+'.pt'),weights_only=True)
 x=torch.load(O/(split+'.pt'),weights_only=True);j=json.loads((O/(split+'.json')).read_text())
 assert torch.equal(x['query_labels'],base['query_labels']) and torch.equal(x['gallery_labels'],base['gallery_labels'])
 err=float((x['ap']-old['consensus_q80_power1.0_ap']).abs().max());assert err<2e-6
 assert len(x['ap'])==len(base['ap']) and j['canonical_max_error']<2e-6
 y=base['query_labels'].numpy();cs=np.unique(y);n=np.array([(y==c).sum() for c in cs]);ix=np.random.default_rng(42).integers(len(cs),size=(2000,len(cs)))
 delta=(x['ap']-base['ap']).double().numpy();sm=np.array([delta[y==c].sum() for c in cs]);draws=100*sm[ix].sum(1)/n[ix].sum(1)
 j.update(delta_baseline=float(100*delta.mean()),ci95=np.quantile(draws,[.025,.975]).tolist(),replay_ap_max_error=err)
 reports[split]=j
rng=np.random.default_rng(42);features=rng.normal(size=(5,8));banks=rng.normal(size=(6,11,8));logits=features@banks.transpose(0,2,1);probs=np.exp(logits-logits.max(-1,keepdims=True));probs/=probs.sum(-1,keepdims=True)
expected=probs.prod(0)**(1/6);expected/=expected.sum(-1,keepdims=True)
actual=semantic_consensus(torch.from_numpy(features),torch.from_numpy(banks),1.).numpy();error=float(np.abs(expected-actual).max());assert error<1e-12
enc=json.loads((O/'encode.json').read_text());assert enc['parameter_hash']=='0a3e740da052f17eecc5516b852a053d5debb58d34b2b3ad95015d836c36bfa0'
result={'reports':reports,'geometric_consensus_max_error':error,'parameter_hash':enc['parameter_hash'],'source_hashes':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.py')},'banks_sha256':hashlib.sha256((O/'banks.pt').read_bytes()).hexdigest()}
(O/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in O.iterdir():
  if f.suffix in ['.py','.pt','.json','.log'] and f.name!='banks.pt':z.write(f,f.name)
raw=(O/'evidence.zip').read_bytes();print('EXPORT',json.dumps({'bytes':len(raw),'chunks':(len(raw)+119999)//120000,'sha256':hashlib.sha256(raw).hexdigest()}))
