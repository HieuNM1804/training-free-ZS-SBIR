from pathlib import Path as P
import numpy as np, csv, json, io, hashlib, zipfile
r=P(__file__).resolve().parent;rec=r/'records'; digest=lambda b:hashlib.sha256(b).hexdigest()
modes='QprojSR FP Qproj SR QprojSham V104 V105 V107 V108 B'.split()
def archive(n,i,y):
 folder=r.parent/'visual-2/V114/full1';short=rec/f'reference{i}.npz'
 if not short.exists():
  f=(folder/'results.zip').read_bytes();assert digest(f)==(folder/'receipt.sha256').read_text().split()[0]; z=zipfile.ZipFile(io.BytesIO(f)); pre=f'split{i}/'
  c=json.loads(z.read(pre+'check.json'));mat=z.read(pre+str(n)+'.npz');assert digest(mat)==json.loads(z.read(pre+str(n)+'.json'))['sha']
  t=np.load(io.BytesIO(mat));cfg=json.loads((r.parent/'CF-strokes/S001/src/config.json').read_text());assert cfg['coverage'][f'sketchy_{i}'][1]==c['ids_sha'][1]
  assert np.array_equal(t['index'],np.arange(n)) and np.array_equal(c['selected'],t['index']) and np.array_equal(t['label'],y)
  np.savez_compressed(short,ids=c['ids_sha'][1],archive_sha=digest(f),y=y,names=c['names'],modes=modes,ap=t['metrics'][:,[list(t['modes']).index(k) for k in modes],2*i-2]*100)
 ref=np.load(short);assert np.array_equal(ref['y'],y) and list(ref['modes'])==modes;return ref

def effect(delta,y):
 c=np.unique(y);m=np.array([delta[y==a].sum(dtype=float) for a in c]);n=np.array([(y==a).sum() for a in c]);ix=np.random.default_rng(42).integers(0,len(c),(10000,len(c)));v=m[ix].sum(1)/n[ix].sum(1)
 return (delta.mean(dtype=float),*np.quantile(v,[.025,.975]),int((m>0).sum()))

def table(name,rows):
 with (r/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def main():
 rows=[];checks=[];classes=[];cost=[];loo=[];pairs=[];cmps=[]
 blobs=zipfile.ZipFile(rec/'tables.zip')
 for i in (1,2):
  def load(key):return np.load(io.BytesIO(blobs.read(f'{i}/{key}.npz')))
  full=load('summary');y=full['y'];n=len(y);base=full['fp'];names=full['names'];ref=archive(n,i,y)
  assert np.array_equal(names,ref['names']) and np.abs(base[:,0]-ref['ap'][:,1]).mean()<.001
  gaps={k:v for j in (0,1) for k,v in json.loads(blobs.read(f'{i}/gaps{j}.json')).items()}
  src=full['loo'].astype(float);zero=src[:,3]==0
  loo.append(dict(split=i,queries=n,sketch=src[:,0].mean(),photo=src[:,4].mean(),no_hit=int(zero.sum()),photo_Pge50=int((zero&(src[:,5]>=50)).sum()),photo_APge80=int((zero&(src[:,4]>=80)).sum()),gap=effect(src[:,4]-src[:,0],y)[:3],audit=full['audit'].tolist()))
  report=[('photo',full,np.arange(n),list(gaps)),('pilot',load('pilot-report'),load('pilot-meta')['indices'],load('pilot-meta')['keys']),('asym',load('asym'),load('asym-meta')['indices'],load('asym').files)]
  if (rec/'interaction.zip').exists():
   extra=zipfile.ZipFile(rec/'interaction.zip');z=np.load(io.BytesIO(extra.read(f'{i}/interaction.npz')));assert np.array_equal(z['ix'],report[-1][2]);report.append(('both',z,z['ix'],[k for k in z if z[k].ndim==2]))
  for phase,data,ix,keys in report:
   fp=data['FP' if phase=='pilot' else 'fp'].astype(float);t=y[ix];old=ref['ap'][ix].astype(float);hard=old.max(1)<50
   assert np.abs(fp[:,0]-base[ix,0]).mean()<.002
   for key in keys:
    a=data[key].astype(float); assert np.isfinite(a).all();delta=a[:,0]-fp[:,0];d,lo,hi,wins=effect(delta,t);q=effect(a[:,0]-old[:,0],t)
    rows.append(dict(split=i,phase=phase,key=key,n=len(ix),ap=a[:,0].mean(),precision=a[:,1].mean(),delta=d,lower=lo,upper=hi,positive_classes=wins,QprojSR=old[:,0].mean(),QprojSham=old[:,4].mean(),d_qsr=q[0],lower_qsr=q[1],upper_qsr=q[2],hard_n=hard.sum(),hard_gain=delta[hard].mean(),hard_rescued=(hard&(a[:,0]>=50)).sum(),new_fail=((a[:,0]<50)&(fp[:,0]>=50)).sum(),recovered200=((a[:,2]>0)&(fp[:,2]==0)).sum(),lost200=((a[:,2]==0)&(fp[:,2]>0)).sum(),mean_gap=gaps.get(key,'') if phase=='photo' else '',d_margin=(a[:,3 if phase=='photo' else 8]-fp[:,3 if phase=='photo' else 8]).mean()))
    for j,name in enumerate(names):
     mask=t==j;classes.append(dict(split=i,phase=phase,key=key,label=name,n=mask.sum(),ap=a[mask,0].mean(),delta=delta[mask].mean()))
    if phase=='pilot':
     pairs.append(dict(split=i,key=key,total=data['count'].sum(),margin=a[:,13].mean(),corrected=a[:,14].mean(),harmed=a[:,15].mean(),win=a[:,16].mean()))
    if phase=='asym':checks.append(dict(split=i,key=key,fixed=a[:,13].sum(),broken=a[:,14].sum(),pairs=a[:,15].sum()))
   if phase in ('pilot','asym'):
    meta=load(phase+'-meta');audit=meta['audit'];assert np.array_equal(audit[:,2],np.rint(audit[:,1]/8));cost.append(dict(split=i,phase=phase,queries=len(ix),seconds=float(meta['seconds']),peak=int(meta['peak']),fallback=audit[:,3].sum()/(len(ix)*8)))
   compare={'pilot':[('cf','local_cf'),('cf','random_cf'),('cf','swap'),('cf','mean16')], 'asym':[('sparse','fixed'),('sparse','local'),('sparse','dense'),('sparse','sham'),('abs','sham'),('abs','omit')], 'both':[('tangent','reverse_cover'),('tangent','bidirectional'),('tangent','unpaired_basis'),('tangent','local_q'),('tangent','random_q'),('spread_interact','spread')], 'photo':[('border_sim','rotate'),('border_sim','periphery'),('border_sim','complement')]}
   for a,b in compare[phase]:
    d,lo,hi,wins=effect(data[a][:,0]-data[b][:,0],t);cmps.append(dict(split=i,phase=phase,a=a,b=b,delta=d,lo=lo,hi=hi,positive_classes=wins))
 for key,val in [('results',rows),('effects',cmps),('class_metrics',classes),('cost',cost),('source',loo),('near_ties',pairs),('top200',checks)]:table(key,val)
if __name__=='__main__':main()
