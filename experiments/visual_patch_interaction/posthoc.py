from report import *
meta,z=load();b=Bootstrap(z['class_ids']);a=z['ap_all'].astype(float)*100
out={}
for k,delta in {'direct_intact':a[:,3]-a[:,1],'direct_additive':a[:,7]-a[:,6],'H_with_direct':a[:,6]-a[:,1],'H_no_direct':a[:,7]-a[:,3],'interaction':(a[:,7]-a[:,6])-(a[:,3]-a[:,1]),'both_interaction':a[:,9]+a[:,1]-a[:,6]-a[:,8]}.items():
 out[k]=b.ci(b.total(delta));print(k,out[k]);
examples=[]
for c in range(25):
 ids=np.where(z['class_ids']==c)[0];d=a[ids,6]-a[ids,1];info=[]
 for j in [ids[d.argmin()],ids[d.argmax()]]:
  info.append(dict(query=str(z['sketches'][j]),fp=a[j,1],padd=a[j,6],hits_delta=int(z['hits200'][j,6])-int(z['hits200'][j,1])))
 examples.append(dict(label=meta['classes'][c],mean=d.mean(),cases=info))
write('interaction_posthoc.json',out);write('examples_posthoc.json',examples)
print(min(examples,key=lambda r:r['mean']));print(max(examples,key=lambda r:r['mean']));
