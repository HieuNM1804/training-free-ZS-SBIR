"""Exhaustive candidate-by-candidate retrieval. Labels are used only after every score is fixed."""
from reciprocal_core import *
from direct_ablation import main,grade,record,deltas
from direct_core import interval


def run(j,m):
    start=time.monotonic()
    q,g,sha,prev=load_bank(j)
    ck=verify(j,m,q,g)
    s,ck['fp_error']=scores(q,g)
    del q,g
    rows,ranks,metrics,maps,L,Y=grade(j,s)
    del s
    assert abs(np.subtract(metrics['fp'],prev['metrics']['fp'])).max()<1.e-7
    y=Y.cpu().numpy()
    fp={k:deltas(maps[k]-maps['fp'],y) for k in KEYS[1:]}
    comp={k:deltas(maps['reciprocal']-maps[k],y) for k in KEYS[2:]}
    d=maps['reciprocal'][:,0]-maps['fp'][:,0]
    oracle=interval(np.maximum(d,0),y)
    print(j,'paired',fp['reciprocal'][0],'vs all',comp['all_sketch'][0],'oracle',oracle,flush=True)
    record('reciprocal_grade',j,sha,ck,metrics,rows,ranks,L,Y,start,vs_fp=fp,vs_control=comp,
           oracle_delta_fp_or_reciprocal_only=oracle,bootstrap_by_class=10000,encode_workers=10)


if __name__=='__main__':main(run)
