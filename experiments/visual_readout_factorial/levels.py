"""Separate absolute readout changes from changes in the U minus R gap."""
from partition import partition
from report import load,Bootstrap,write,np

def levels(x):
    def pick(offset):
        data=np.zeros_like(x,dtype=float)
        data[:,6:25:2]=x[:,5+offset:24+offset:2]
        return partition(data)
    r=pick(0);u=pick(1);g=partition(x)
    for k in g:np.testing.assert_allclose(u[k]-r[k],g[k],atol=1e-9,rtol=0)
    return r,u

def audit():
    meta,z=load();bs=Bootstrap(z['class_ids']);result={}
    for name,x in [('ap',100*z['ap_all'].astype(float)),('ap200',100*z['ap200'].astype(float)),
      ('hits',z['hits200'].astype(float)),('source',100*z['path_data'][:,7,:,2].astype(float)),
      ('margin',z['path_data'][:,5,:,0].astype(float)),('deep',100*z['path_data'][:,3,:,1].astype(float))]:
        r,u=levels(x)
        result[name]={}
        for k in ['total','sketch','photo','sketch_FP','sketch_Route','photo_FP','photo_Route','bias','cls','mlp']:
            result[name][k]={key:bs.ci(bs.total(y[k]))for key,y in [('root',r),('unit',u)]}
            result[name][k]['both_down']=int(((bs.total(r[k])<0)&(bs.total(u[k])<0)).sum())
    write('interaction.json',result)
if __name__=='__main__':audit()
