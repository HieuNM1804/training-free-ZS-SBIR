from pathlib import Path
import sys,json,hashlib,zipfile
import numpy as np
import torch
P=Path('/kaggle/working/clip-rank');O=P/'matching-capacity-audit'
sys.path.insert(0,str(P/'contour-occupancy'))
import data
from counts import counts,measure,fixture

@torch.inference_mode()
def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    check=fixture();summary={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        classes=json.loads((P/'sketchy/classes.json').read_text())[split]
        data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
        _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes);del q,g
        d=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
        assert torch.equal(ql[d['selected']],d['query_labels']) and torch.equal(gl,d['gallery_labels'])
        ql=ql.numpy();gl=gl.numpy();n=int(max(ql.max(),gl.max()))+1;reports={};raw={}
        for name,(qc,gc) in d['partitions'].items():
            a=counts(qc.numpy(),ql,n);b=counts(gc.numpy(),gl,n)
            reports[name],raw[name]=measure(a,b)
        summary[split]=reports
        torch.save(raw,O/(split+'-counts.pt'))
        (O/(split+'.json')).write_text(json.dumps(reports,indent=2))
        print(split,json.dumps(reports['coupled']),flush=True)
    report=dict(fixture=check,results=summary,label_assisted=True,retrieval_method=False,gradients=False,training=False)
    report['source_hashes']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.py')}
    (O/'verification.json').write_text(json.dumps(report,indent=2))
    with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.iterdir()):
            if f.suffix in ['.json','.pt','.py']:z.write(f,f.name)
    raw=(O/'evidence.zip').read_bytes()
    print('EXPORT',json.dumps(dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())),flush=True)

if __name__=='__main__':main()
