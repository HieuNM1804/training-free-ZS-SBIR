"""Post hoc, Ext-1 only. Contrast direction with displacement. Use saved evaluations only."""
from report import *
meta,z=load(); bs=Bootstrap(z['class_ids']);ap=z['ap_all'].astype(float)*100
x=z['pair_changes'][:,:15,:2].astype(float)
rate=np.column_stack((np.zeros(len(x)),100*(x[:,:,0]-x[:,:,1])/z['joint'].sum((1,2,3))[:,None]))
a={}
for i,j in [(11,1),(11,5),(11,10),(2,11),(2,5),(2,10),(10,1),(2,9),(11,8),(11,9)]:
 name=MODES[i]+'-'+MODES[j]
 t={k:bs.ci(bs.total(v[:,i]-v[:,j])) for k,v in dict(ap=ap,ap200=100*z['ap200'].astype(float),pair_pp=rate,hits=z['hits200'].astype(float)).items()}
 d=ap[:,i]-ap[:,j];t['sketch_up']=int((d>0).sum());t['sketch_down']=int((d<0).sum());t['abs_delta_ap']=bs.ci(bs.total(abs(d)));t['examples']=[]
 for sign in [1,-1]:
  ids=np.where(sign*d>0)[0];k=ids[np.argmin(abs(d[ids]-np.median(d[ids])))]
  t['examples'].append([str(z['sketches'][k]),ap[k,[j,i]],z['hits200'][k,[j,i]],z['tail'][k,[j,i],6]])
 a[name]=t;print(name,t['ap'],t['pair_pp']['mean'],t['pair_pp']['ci95'],t['abs_delta_ap']['mean'])
write('angle_control.json',a)
