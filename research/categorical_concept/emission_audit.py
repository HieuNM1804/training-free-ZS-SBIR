from pathlib import Path
import sys,json
import numpy as np
import torch
from scipy.special import gammaln
from scipy.spatial.distance import jensenshannon
P=Path('/kaggle/working/clip-rank');O=P/'categorical-concept-control'
sys.path.insert(0,str(P/'contour-occupancy'))
import data

def marginal(c):
    a=1/c.shape[-1]
    return gammaln(1)-gammaln(1+c.sum(-1))+(gammaln(c+a)-gammaln(a)).sum(-1)

def count(v,y,n):return np.bincount(y*601+v,minlength=n*601).reshape(n,601)

@torch.inference_mode()
def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;report={}
    db=torch.load(P/'drawing.pt',weights_only=True).cuda();pb=torch.load(P/'photo.pt',weights_only=True).cuda()
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        classes=json.loads((P/'sketchy/classes.json').read_text())[split]
        data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
        _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
        qv=(100*q.cuda()@db.T).softmax(-1).mean(1).argmax(1).cpu().numpy()
        gv=(100*g.cuda()@pb.T).argmax(1).cpu().numpy();ql=ql.numpy();gl=gl.numpy();n=len(classes)
        a=count(qv,ql,n);b=count(gv,gl,n);js=jensenshannon(a,b,axis=1)**2
        bf=marginal(a+b)-marginal(a)-marginal(b)
        halves={};rng=np.random.default_rng(42)
        for name,v,y in [('query',qv,ql),('photo',gv,gl)]:
            first=np.zeros((n,601));second=first.copy()
            for c in range(n):
                ids=rng.permutation(np.flatnonzero(y==c));mid=len(ids)//2
                first[c]=np.bincount(v[ids[:mid]],minlength=601);second[c]=np.bincount(v[ids[mid:]],minlength=601)
            halves[name]=dict(js=(jensenshannon(first,second,axis=1)**2).tolist(),merge_factor=(marginal(first+second)-marginal(first)-marginal(second)).tolist())
        partitions=torch.load(O/(split+'.pt'),weights_only=True)['partitions'];groups={}
        for name,(qc,gc) in partitions.items():
            groups[name]={}
            for domain,v,y in [('query',qv,qc.numpy()),('photo',gv,gc.numpy())]:
                c=count(v,y,int(y.max())+1);size=c.sum(1);c=c[size>0];size=size[size>0]
                groups[name][domain]=dict(groups=len(c),single_word_groups=int(((c>0).sum(1)==1).sum()),median_distinct_words=float(np.median((c>0).sum(1))),weighted_majority_fraction=float(c.max(1).sum()/size.sum()))
        balanced=[];rng=np.random.default_rng(137)
        for c in range(n):
            qi=rng.permutation(np.flatnonzero(ql==c));gi=rng.permutation(np.flatnonzero(gl==c))
            m=min(len(qi),len(gi))//2;assert m>0
            qa=np.bincount(qv[qi[:m]],minlength=601);qb=np.bincount(qv[qi[m:2*m]],minlength=601)
            ga=np.bincount(gv[gi[:m]],minlength=601);gb=np.bincount(gv[gi[m:2*m]],minlength=601)
            row=dict(per_group_samples=m,cross_js=float(jensenshannon(qa,ga)**2),query_js=float(jensenshannon(qa,qb)**2),photo_js=float(jensenshannon(ga,gb)**2))
            for label,x,y in [('cross',qa,ga),('query',qa,qb),('photo',ga,gb)]:row[label+'_merge_factor']=float(marginal(x+y)-marginal(x)-marginal(y))
            balanced.append(row)
        report[split]=dict(classes=classes,query_counts=a.tolist(),photo_counts=b.tolist(),cross_js=js.tolist(),cross_merge_factor=bf.tolist(),halves=halves,label_assisted=True,partition_word_profiles=groups,balanced=balanced)
        print('BALANCED',split,json.dumps({k:float(np.median([r[k] for r in balanced])) for k in ['cross_js','query_js','photo_js']}),flush=True)
        print(split,json.dumps(dict(median_js=float(np.median(js)),positive_same_class_merge=int((bf>1e-8).sum()),classes=n,median_within_query_js=float(np.median(halves['query']['js'])),median_within_photo_js=float(np.median(halves['photo']['js'])))),flush=True)
    (O/'emission-audit.json').write_text(json.dumps(report))

if __name__=='__main__':main()
