from pathlib import Path
import sys,json,time,hashlib,zipfile
import numpy as np
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'relational-geometry-audit'
sys.path.insert(0,str(P/'contour-occupancy'))
import data
from matching import assess,fixture

def centroids(x,labels):
    x=x.cpu().double().numpy();labels=labels.numpy();rng=np.random.default_rng(42)
    all_rows=[];first=[];second=[]
    for label in np.unique(labels):
        ids=rng.permutation(np.flatnonzero(labels==label));mid=len(ids)//2
        assert mid>0
        all_rows.append(x[ids].mean(0));first.append(x[ids[:mid]].mean(0));second.append(x[ids[mid:]].mean(0))
    return [np.stack(v) for v in [all_rows,first,second]]

@torch.inference_mode()
def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;report=dict(fixture=fixture(),splits={})
    db=torch.load(P/'drawing.pt',weights_only=True).cuda();pb=torch.load(P/'photo.pt',weights_only=True).cuda()
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
        data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
        _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
        assert torch.equal(ql.unique(),gl.unique()) and len(ql.unique())==len(classes)
        q=q.cuda();g=g.cuda();rows={};saved={}
        features={'native':(normalize(q.mean(1),dim=-1),g),'semantic':((100*q@db.T).softmax(-1).mean(1),(100*g@pb.T).softmax(-1))}
        for mode,(qx,gx) in features.items():
            qc=centroids(qx,ql);gc=centroids(gx,gl)
            for condition,(a,b) in {'cross_domain':(qc[0],gc[0]),'query_halves':(qc[1],qc[2]),'gallery_halves':(gc[1],gc[2])}.items():
                key=mode+'_'+condition;rows[key],saved[key]=assess(a,b)
        rows['seconds']=time.time()-start;report['splits'][split]=rows
        torch.save(saved,O/(split+'.pt'));print(split,json.dumps(rows),flush=True)
    report.update(label_assisted=True,retrieval_method=False,gradients=False,training=False)
    report['sources']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.py')}
    (O/'verification.json').write_text(json.dumps(report,indent=2))
    with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.iterdir()):
            if f.suffix in ['.py','.pt','.json']:z.write(f,f.name)
    raw=(O/'evidence.zip').read_bytes();print('EXPORT',json.dumps(dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())),flush=True)

if __name__=='__main__':main()
