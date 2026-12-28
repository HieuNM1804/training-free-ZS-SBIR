from pathlib import Path as P
import ast,json,re,hashlib
r=P(__file__).resolve().parents[2]
g=r/'.method-worktrees/paired-context-prompts/docs/results/one-sketch/P87'
v={n:s.removesuffix('</w>') for s,n in json.loads((r/'.review/runtime-restore/vocab.json').read_bytes()).items()}
plans=[s for s in (g/'plan.md').read_text('utf8').splitlines() if s.startswith('Q') and ' | ' in s]
assert len(plans)==40
from collections import Counter
hits=Counter()
for i in [0,1]:
 p=g/f'g{i}';w='experiments/one_sketch/worker.py';source=(p/w).read_bytes()
 assert hashlib.sha256(source).hexdigest()==json.loads((p/'lock87.json').read_bytes())[w]
 ns={t.targets[0].id:ast.literal_eval(t.value) for t in ast.parse(source).body if isinstance(t,ast.Assign) and isinstance(t.targets[0],ast.Name) and t.targets[0].id in ('Q','P','PAIRS','MODES')}
 suffix=ast.literal_eval(re.search('if role and j==1:suffix=(.*)',source.decode()).group(1))
 phrase=lambda ids:' '.join(v[n] for n in ids)
 for (a,b),name in zip(ns['PAIRS'],ns['MODES'][1:],strict=True):
  key=f'Q{a}P{b}'
  assert name==('Z' if not a and not b else key)
  q=phrase(ns['Q'][a])+' {word}.';photo=phrase(ns['P'][b])+' {word}'+(', '+phrase(suffix[1:-2]) if b==1 else '')+'.'
  assert ' | '.join([key,q,photo]) in plans,(key,q,photo)
  hits[key]+=1
 print(i,len(ns['PAIRS']))
assert len(hits)==40 and hits['Q0P0']==2 and sum(hits.values())==41
print('40 distinct across GPUs; only repeat is Z')
