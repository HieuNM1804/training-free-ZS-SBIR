from pathlib import Path
import sys,json,time
import numpy as np
import torch
from scipy.special import gammaln
from evidence import integrated,fixture
P=Path('/kaggle/working/clip-rank');O=P/'hierarchical-emission-diagnosis'
sys.path.append(str(P/'shared-support-diagnosis'))
from metrics import assess,assignment_fixture

def common(c):
    alpha=1/len(c)
    return float(-gammaln(c.sum()+1)+(gammaln(c+alpha)-gammaln(alpha)).sum())

def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);started=time.time()
    checks=dict(evidence_fixture=fixture(),assignment_fixture=assignment_fixture())
    source=json.loads((P/'prompt-emission-factorial/results.json').read_text())[split]
    rng=np.random.default_rng(137);aa=[];bb=[]
    for row in source['rows']:
        q=np.array(row['counts']['query_drawing'][0],dtype=np.int64)
        g=np.array(row['counts']['photo_photo'][0],dtype=np.int64)
        assert q.sum()==g.sum();size=min(32,int(q.sum()))
        aa.append(rng.multivariate_hypergeometric(q,size));bb.append(rng.multivariate_hypergeometric(g,size))
    a=np.stack(aa);b=np.stack(bb);n=len(a)
    assert np.array_equal(a.sum(1),b.sum(1))
    la=[integrated(c) for c in a];lb=[integrated(c) for c in b];hierarchy=np.empty((n,n))
    for i,x in enumerate(a):
        for j,y in enumerate(b):hierarchy[i,j]=integrated(x,y)-la[i]-lb[j]
        print(split,'row',i+1,n,flush=True)
    equal=np.array([[common(x+y)-common(x)-common(y) for y in b] for x in a])
    intersection=(a>0).astype(int)@(b>0).astype(int).T
    union=(a>0).sum(1)[:,None]+(b>0).sum(1)[None,:]-intersection
    cosine=(a/np.linalg.norm(a,axis=1,keepdims=True))@(b/np.linalg.norm(b,axis=1,keepdims=True)).T
    matrices=dict(hierarchical_base=hierarchy,common_frequency=equal,jaccard=intersection/union,count_cosine=cosine)
    reports={};assignments={}
    for name,matrix in matrices.items():
        assert np.isfinite(matrix).all();reports[name],assignments[name]=assess(matrix)
    torch.save(dict(matrices={k:torch.from_numpy(v) for k,v in matrices.items()},assignments={k:torch.from_numpy(v) for k,v in assignments.items()},query_counts=torch.from_numpy(a),photo_counts=torch.from_numpy(b),classes=source['classes']),O/(split+'.pt'))
    report=dict(split=split,reports=reports,checks=checks,per_domain_sample_counts=a.sum(1).tolist(),seconds=time.time()-started,label_assisted=True,retrieval_method=False,gradients=False,training=False)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));print('DONE',split,json.dumps(report),flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
