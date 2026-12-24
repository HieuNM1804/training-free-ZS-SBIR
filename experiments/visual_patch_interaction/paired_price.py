from report import *
meta,z=load();b=Bootstrap(z['class_ids']);s=lambda x:b.ci(b.total(x));cost={};out={}
for j in [3,4,5,6,7]:
 v=z['path_data'][:,0,j];f,h=v[:,12:14].T;r,n,w=100*v[:,9:12].T
 assert (np.minimum(f,h)>0).all()
 c=np.minimum(f,h)*(r/f-n/h);u=r-n-c;cost[MODES[j]]=np.stack([u,c,w,u+c+w])
 np.testing.assert_allclose(u+c+w,100*(z['ap_all'][:,j].astype(float)-z['ap_all'][:,1]),atol=1.e-4)
for a,k in [('P01','Psham'),('P01','P00'),('P01','Padd'),('P01add','P01')]:
 d=cost[a]-cost[k];o=out[a+'-'+k]={}
 for l,t in zip(['surplus','matched','shared','ap'],d):
  o[l]=s(t);print(a,k,l,np.round([o[l]['mean'],*o[l]['ci95']],4),o[l]['up'])
write('paired_price_posthoc.json',out)
P=D.parent/'P117';print('transfer')
for split,v in read(P/'repair/result.json').items():print(split,v['n'],[(key,round(m['mean'],4)) for key,m in v['map'].items()])
for name in ['sketchy_2','tuberlin']:
 a=read(P/'replica'/(name+'.json'));assert a['lock']==sha((P/'repair/lock.json').read_bytes()) and a['numeric_and_fixed'];assert a['rgb'][0]==read(P/'repair'/name/'summary.json')['gallery_rgb_sha256'];print(name,a['exact'],a['probes'][5]['checks']['P01']['native'])
