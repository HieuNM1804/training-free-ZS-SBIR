from pathlib import Path
import numpy as np, hashlib
root=Path(__file__).resolve().parents[2]
d=root/'docs/results/paired-prompt'
old=root.parent/'photo-posterior-pooling/docs/results/paired-prompt'
r=np.load(root.parent/'semantic-witness-partitions/docs/results/ext1-pair-replay/native_support.npz')
y=r['g'][r['s']]; draw=np.random.default_rng(42).integers(25,size=(5000,25)); den=np.bincount(y)[draw].sum(1)
a=np.load(old/'goal23_pooling.npz'); assert a['cache']==r['cache']
scores={'Z':a['result'][0], 'arithmetic':a['result'][2]}
for i in (0,1):
 for tag in ['vote','shared']:
  z=np.load(d/f'goal23_{tag}{i}.npz'); assert z['cache']==a['cache'] and z['err'].max()<1e-6
  scores.update(dict(zip(z['mode'],z['result'])))
repeat=abs(scores['reverse1']-scores['reverse'])
print('repeat max, n, mean by column',repeat.max(0),(repeat>0).sum(0),repeat.mean(0,dtype=float))
def compute(x):
 sums=np.bincount(y,weights=x);return [x.mean(),*np.quantile(sums[draw].sum(1)/den,[.025,.975]),int(sum(sums>0))]
rows=['| Biến thể | mAP | P100 | mAP200 | P200 | Δ mAP [CI95] | Lớp tăng |','|---|---:|---:|---:|---:|---:|---:|']
for name,x in scores.items():
 m=100*x.astype(float).mean(0);delta=compute(100*(scores['reverse1'][:,0].astype(float)-x[:,0]));rows.append('| '+name+' | '+' | '.join('%.4f'%v for v in m)+' | %.4f [%.4f, %.4f] | %d |'%tuple(delta))
print('\n'.join(rows));(d/'ablations.md').write_text('# So sánh trên Ext‑1\n\n'+'\n'.join(rows)+'\n\nΔ là mAP của reverse1 trừ từng hàng. Bootstrap ghép 25 lớp, 5.000 lần, seed 42. reverse là lượt tính lại để đối chiếu. l21 và l210 khởi tạo bằng âm khoảng cách Euclid của CLIP và truyền xuôi 1 và 10 vòng.\n',encoding='utf8')
h,added,lost=np.load(d/'goal23_shared0.npz')['stats'].T;v=np.load(old/'goal23_depth.npz')['info'][0];delta=np.load(d/'ties23.npz')['info'];print('net',compute(delta[:,3]-delta[:,0]),added.mean(),lost.mean()); print('head/rest',compute(100*(h-v[:,0])),compute(100*(scores['reverse'][:,0]-h-v[:,1])))
