from access import remote
from pathlib import Path
import json
code="import json,numpy as np\nout=[]\nfor k in range(2):\n path=Path('/kaggle/working/wrong308a')/str(k)\n meta=json.loads((path/'encoded.json').read_text());z=np.load(path/'eval.npz')\n out.append(dict(counts=np.bincount(z['p']).tolist(),gallery=meta['gallery'],psha=meta['psha'],n=meta['n'],qsha=meta['qsha']))\nprint(json.dumps(out))"
info=json.loads(remote(code))
Path(__file__).with_name('counts.json').write_text(json.dumps(info,indent=2))
