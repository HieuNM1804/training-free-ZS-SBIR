from report import *

def summarize():
    m,z=load();bs=Bootstrap(z['class_ids']);names=m['modes'];h=z['path_data'];s=h[:,-1];ap=z['ap_all'].astype(float)*100
    assert 1<=s[:,:,0].min()<=s[:,:,0].max()<=17100
    assert ((s[:,:,1]>=1)&(s[:,:,1]<=s[:,:,0])).all()
    assert ((s[:,:,2]>=0)&(s[:,:,2]<=1)).all()
    assert np.all((ap-100*s[:,:,5])>=-2.e-5)
    stat=lambda a:bs.ci(bs.total(a))
    d={}
    for k,n in enumerate(names):
        u=s[:,k];b=s[:,1];v=h[:,:4,k];o={}
        for j,tag in enumerate(('E','Cother','outside','tie')):
            weights=bs.total(v[:,j,0]);good=lambda col:bs.ci(bs.total(v[:,j,col]),weights)
            if j!=3:o[tag]={lab:good(i) for i,lab in enumerate(['w','KD','KD_ties','raw_margin','cos','cos_ties']) if i}
        d[n]=dict(source_auc=stat(u[:,2]*100),source_top10=stat((u[:,0]<=10)*100.),source_class_top10=stat((u[:,1]<=10)*100.),delta_auc_FP=stat(100*(u[:,2]-b[:,2])),delta_non_source_AP_FP=stat(100*(u[:,5]-b[:,5])),source_gap=stat(u[:,3]),class_gap=stat(u[:,4]),groups=o)
    d['max_ledger_error']=np.abs(h[:,:4,1,0].sum(1)-1+ap[:,1]/100).max()
    d['stable_classes']={k:int(np.sum(bs.total(h[:,j,0,0])>0)) for j,k in enumerate(('E','Cother','outside','ties'))}
    delta=ap[:,6]-ap[:,1]
    d['examples']=[dict(row=i,clip=ap[i,0],fp=ap[i,1],both=ap[i,6],matched=ap[i,13],src_FP=s[i,1,0],src_Both=s[i,6,0]) for i in (int(delta.argmax()),int(delta.argmin()))]
    write('source.json',d)
    print('Source',D,d['Both']['delta_auc_FP'],d['Both']['delta_non_source_AP_FP'],d['stable_classes'])
if __name__=='__main__': summarize()
