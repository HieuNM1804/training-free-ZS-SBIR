"""P220. Post-evaluation credit by fixed CLIP depth, grouped by query class."""
from check import D,P,rd,sha,np,Path,json
jobs={'P205':[('RFP','BothL'),('PL','BothL'),('RL','BothL'),('RFP','RL')], 'P207':[('NativeQOff','CLIP'),('NativePOff','CLIP'),('NativeOff','CLIP'),('TextQOff','TextNative'),('TextPOff','TextNative'),('TextOff','TextNative'),('Best202','SketchOn'),('Reverse','SketchOn'),('PhotoNoL','SketchOn')]}
out=dict(lock=sha(P/'matched.md'),code=sha(Path(__file__)));W=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)
for t,pairs in jobs.items():
 d=D/t;v=rd(d/'validation.json');assert v['baseline_exact'] and v['N']==14179
 col=[];Y=[];Q=[];err=0.0
 for g in v['shards']:
  fs=sorted((d/'segments'/str(g['shard'])).glob('*.npz'));assert len(fs)==len(g['segments'])==71 and g['exit']==0
  for f,h in zip(fs,g['segments']):
   m=rd(f.with_suffix('.json'));assert sha(f)==m['sha']==h
   with np.load(f)as z:
    Y.extend(z['class_ids']);Q.extend(z['sketches']);a=z['path_data'][:,7];b=[z[k].astype(float)for k in ['ap1_100','ap101_200','ap201_1000','ap1001_end']];ap=z['ap_all'].astype(float);err=max(err,float(abs(sum(b)-ap).max()));assert err<=4*np.finfo(np.float32).eps;col.append(np.stack([ap,z['ap200'],*b,b[-1]-sum(b[:-1]),a[:,:,2],a[:,:,3],a[:,:,4],a[:,:,5]],2)*100)
 x=np.concatenate(col);y=np.array(Y);n=np.bincount(y);assert len(y)==len(set(Q))==14179
 if t=='P205':base=Q,Y,x[:,0]
 assert base[:2]==(Q,Y);np.testing.assert_array_equal(base[2],x[:,0]);out[t]=sha(d/'validation.json');out['max_error_'+t]=err;print(t,err)
 for i,j in pairs:
  z=x[:,m['modes'].index(i)]-x[:,m['modes'].index(j)];a=np.stack([np.bincount(y,weights=c)for c in z.T],1);ci=np.percentile((W@a)/(W@n)[:,None],[2.5,97.5],axis=0).T
  key=i+'-'+j;out[key]=dict(mean=z.mean(0).tolist(),ci=ci.tolist(),up=(a>0).sum(0).tolist(),classes=(a/n[:,None]).tolist());print(key,np.round(z.mean(0),3),np.round(ci[[6,7]],3).tolist(),(a>0).sum(0)[[6,7]])
f=P/'matched.json';data=(json.dumps(out,allow_nan=False,indent=1)+'\n').encode()
if f.exists():assert f.read_bytes()==data
else:f.write_bytes(data)
