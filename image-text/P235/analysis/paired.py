from literal import *
from archive235 import pair
names=['CLIP','Route','FP']+[m+l for l in ('R','QFP','PFP','FP','QImg0','PImg0','QTxt0','PTxt0','QAlt','PAlt')for m in ('Dot','Cos')]
Cref={'DotR':'DotR','CosR':'Unit','DotFP':'DotF','CosFP':'UnitFP','CLIP':'CLIP','Route':'Route','FP':'FP'}
def read():
    a=np.empty((len(q),len(names),3),dtype=float)
    for j in (0,1):
        info=json.loads((R/f'paired{j}_done.json').read_text());assert info['gallery']==meta['gallery'] and info['model']==meta['model'] and info['qsha']==sha('\n'.join(q[j::2]).encode())
        a[j::2]=np.load(R/f'paired{j}_check.npz')['x']
    assert np.isfinite(a).all() and (a>=0).all() and (a[:,:,:2]<=1).all() and (a[:,:,2]<=200).all()
    a[:,:,:2]*=100
    return dict(zip(names,a.transpose(1,0,2)))
def summary(f):
    res={};g=good[y];h=H['q'][:,1,0,2];fp=H['q'][:,1,0,0];h0=g&~h
    for k,x in f.items():
        a=x[:,0];e=x[:,2]==0;b=f['DotR' if k.startswith('Dot')else 'CosR'] if k not in ('CLIP','Route','FP') else f['CLIP'];empty=b[:,2]==0;t=a-b[:,0]
        v=res[k]=dict(ap=a.mean(),p100=x[:,1].mean(),hits=x[:,2].mean(),empty=int(e.sum()),delta=ci(t),lost=int((e&~empty).sum()),fixed=int((~e&empty).sum()),gain=int((t>0).sum()),hurt=int((t<0).sum()),fp_name_rescue=ci(t*h0*fp),fp_name_lost=ci(t*h*g*~fp),fp_name_same=ci(t*g*(h==fp)))
        if k in Cref:
            old=d[Cref[k]];v.update(mean_error=a.mean()-old[:,0].mean(),mae=np.abs(a-old[:,0]).mean(),maxe=np.abs(a-old[:,0]).max(),diff_empty=int((e!=(old[:,2]==0)).sum()))
        if k in ('DotR','CosR'):
            v.update(literal_empty=int((g&e).sum()),empty_top10=int((g&e&h).sum()),miss_ap=a[h0].mean(),hit_ap=a[g&h].mean(),miss_ap80=int(((a>=80)&h0).sum()),loss_share=(100-a)[h0].sum()/(100-a)[g].sum(),miss_visual=int((e&(f['Route'][:,2]<20)).sum()))
    return res
