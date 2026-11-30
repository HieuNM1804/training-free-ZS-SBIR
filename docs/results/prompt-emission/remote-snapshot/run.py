from pathlib import Path
import sys,json,hashlib,zipfile
import numpy as np
import torch
P=Path('/kaggle/working/clip-rank');O=P/'prompt-emission-factorial'
sys.path.insert(0,str(P/'contour-occupancy'))
import data
from emission_stats import assess

@torch.inference_mode()
def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;result={};checks={}
    banks={k:torch.load(P/(k+'.pt'),weights_only=True).cuda() for k in ['drawing','photo']}
    previous=json.loads((P/'categorical-concept-control/emission-audit.json').read_text())
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        classes=json.loads((P/'sketchy/classes.json').read_text())[split]
        data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
        _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
        q=q.cuda();g=g.cuda();votes=dict(query={},photo={})
        for name,bank in banks.items():
            votes['query'][name]=(100*q@bank.T).softmax(-1).mean(1).argmax(1).cpu().numpy()
            votes['photo'][name]=(100*g@bank.T).argmax(1).cpu().numpy()
        rows,summary=assess(votes,ql.numpy(),gl.numpy(),len(classes))
        old=previous[split]['balanced'];errors=[]
        for row,ref in zip(rows,old):
            assert row['samples']==ref['per_group_samples']
            for key,rkey in [('cross','cross_js'),('query_within','query_js'),('photo_within','photo_js')]:errors.append(abs(row['comparisons']['drawing_photo'][key]-ref[rkey]))
        error=max(errors);assert error<1e-12
        summary['previous_replay_max_error']=error;checks[split]=summary
        result[split]=dict(classes=classes,rows=rows,summary=summary)
        print(split,json.dumps(summary),flush=True)
    (O/'results.json').write_text(json.dumps(result))
    checks['sources']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.py')}
    (O/'verification.json').write_text(json.dumps(checks,indent=2))
    with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.iterdir()):
            if f.suffix in ['.py','.json']:z.write(f,f.name)
    raw=(O/'evidence.zip').read_bytes();print('EXPORT',json.dumps(dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())))

if __name__=='__main__':main()
