from strokegrid_geom import *
import numpy as np

t.set_num_threads(1);t.manual_seed(42)
g=Geometry('cpu');yy,xx=np.indices((224,224));i=(yy//32)*7+xx//32
for kind in ['noise','blank','line']:
    a=t.randint(0,256,(224,224,3),dtype=t.uint8) if kind=='noise' else t.full((224,224,3),255,dtype=t.uint8)
    if kind=='line':a[63:65,8:205]=0
    ink,w=g.transport(a);im=views(a);m=(255-a.numpy().astype(float)).mean(2)/255
    for j,(dy,dx) in enumerate(OFFSETS):
        u,v=yy+dy,xx+dx;ok=(u>=0)&(v>=0)&(u<224)&(v<224)
        target=np.ones((224,224,3),dtype=np.uint8)*255;target[u[ok],v[ok]]=a.numpy()[ok]
        assert np.array_equal(im[j+1].numpy(),target)
        manual=np.zeros((49,49));np.add.at(manual,(i[ok],7*(u[ok]//32)+v[ok]//32),m[ok]/1024)
        assert np.abs(w[j].numpy()-manual).max()<1.e-6
    f=F.normalize(t.randn(4,512));p=F.normalize(t.randn(4,49,512),dim=-1);idx,b=g.measure(a,f,p)
    assert b.isfinite().all() and len(idx.unique())==12
    for row in b[b[:,5]>0]:
        s,d=int(row[0]),int(row[6]);assert not (w[:,s]*w[:,d]).any()
        assert .5<=ink[d]/ink[s]<=2 and s!=d and row[9]<=.5
    if kind=='blank':assert b[:,4:6].sum()==0
print('geometry OK, 3 patterns, 3 displacements')
