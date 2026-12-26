"""Post hoc P204 diagnostic. Read only scored queries after the independent scorer exits."""
import numpy as np
from report import load, Bootstrap, write

def assess():
    meta,z=load()
    bs=Bootstrap(z['class_ids'])
    stat=lambda x:bs.ci(bs.total(x))
    m=meta['modes']
    src=z['path_data'][:,7].astype(float)
    ap=100*z['ap_all'].astype(float)
    assert src.shape==(14179,20,6) and np.all((src[:,:,2]>=0)&(src[:,:,2]<=1))
    assert np.all(src[:,:,1]<=src[:,:,0])
    metrics=dict(class_ap=ap,photo_win=100*src[:,:,2],photo_rank=src[:,:,0],within_rank=src[:,:,1],
                 photo_top10=100.*(src[:,:,0]<=10),photo_within_top10=100.*(src[:,:,1]<=10),
                 source_margin=src[:,:,3],class_margin=src[:,:,4],other_credit=100*src[:,:,5])
    result={'scope':'post hoc, same source IDs as P204, no lookup at inference', 'modes':{},'pairs':{}}
    for i,mode in enumerate(m):
        result['modes'][mode]={k:float(x[:,i].mean()) for k,x in metrics.items()}
    for key in ['Best202-PhotoNoL','Best202-Best201','Best202-RFP','Best202-FP','Best202-CLIP','RL-RFP','UL-UFP','RShape-RFP','ROrder-RFP']:
        a,b=map(m.index,key.split('-'))
        d={k:x[:,a]-x[:,b] for k,x in metrics.items()}
        rec={k:stat(x) for k,x in d.items()}
        rec['photo_credit']=stat(d['class_ap']-d['other_credit'])
        rec['signs_ap_by_photo_win_neg_tie_pos']=np.bincount(((np.sign(d['class_ap'])+1)*3+np.sign(d['photo_win'])+1).astype(int),minlength=9).reshape(3,3)
        result['pairs'][key]=rec
        print(key,[(k,np.round([rec[k]['mean'],*rec[k]['ci95']],3).tolist())for k in ['class_ap','photo_win','photo_rank','photo_within_top10','photo_credit']],rec['signs_ap_by_photo_win_neg_tie_pos'][2])
    write('source.json',result)

if __name__=='__main__':assess()
