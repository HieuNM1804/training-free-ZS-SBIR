from pathlib import Path
import json,hashlib,zipfile
import numpy as np
import torch
from matching import graph
P=Path('/kaggle/working/clip-rank/relational-geometry-audit')
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
hashes={};replay_checks={}
for split in ['sketchy_1','sketchy_2','tuberlin']:
    source=P/(split+'.pt');hashes[source.name]=hashlib.sha256(source.read_bytes()).hexdigest()
    raw=torch.load(source,weights_only=False);compact={}
    for name,record in raw.items():
        compact[name]={k:torch.from_numpy(v.copy()) for k,v in record.items() if k not in ['query','gallery']}
        for domain in ['query','gallery']:
            x=record[domain];x=x/np.linalg.norm(x,axis=1,keepdims=True)
            stored=record[domain+'_graph'];replayed=graph(record[domain])
            assert np.array_equal(replayed,stored)
            adjacency=x@x.T;np.fill_diagonal(adjacency,0.)
            explicit=np.einsum('ik,jk->ij',x,x,optimize=False);np.fill_diagonal(explicit,0.)
            independent_error=float(np.max(np.abs(explicit-stored)))
            shared_operand_error=float(np.max(np.abs(adjacency-stored)))
            assert independent_error<1e-12 and shared_operand_error<1e-12
            replay_checks[split+'_'+name+'_'+domain]=dict(exact_original_expression=True,independent_sum_error=independent_error,shared_operand_error=shared_operand_error)
    torch.save(compact,P/(split+'-compact.pt'))
(P/'artifact-hashes.json').write_text(json.dumps(hashes,indent=2))
(P/'graph-replay.json').write_text(json.dumps(replay_checks,indent=2))
with zipfile.ZipFile(P/'compact-evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(P.iterdir()):
        if f.suffix in ['.py','.json','.log'] or f.name.endswith('-compact.pt'):z.write(f,f.name)
raw=(P/'compact-evidence.zip').read_bytes();print('EXPORT',json.dumps(dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())))
