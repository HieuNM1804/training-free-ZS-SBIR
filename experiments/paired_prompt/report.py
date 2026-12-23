from pathlib import Path
import hashlib, numpy as np,sys,json
root=Path(__file__).resolve().parents[2]
old=root.parent/'semantic-witness-partitions'
base=old/'docs/results/ext1-pair-replay/native_support.npz'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def report(path):
 f=Path(path).resolve();tag=f.stem[7:];z=np.load(f);ref=np.load(base);w=f.parents[3];mod=w/('experiments/sketch_dpp' if tag=='diverse' else 'experiments/paired_prompt')/(tag+'.py')
 assert z['code']==sha(mod) and z['ref']==sha(base) and z['ck']==ref['ck'] and z['cache']==ref['cache']
 assert z['runner']==sha(root/'experiments/paired_prompt/run.py') and z['metric']==sha(old/'tf_sbir/metrics.py') and z['errors'].max()<1.e-6
 y=ref['g'][ref['s']];_,ids=np.unique(y,return_inverse=True);draw=np.random.default_rng(42).integers(25,size=(5000,25));counts=np.bincount(ids);rng=counts[draw].sum(1)
 def stat(d):
  sums=np.bincount(ids,weights=d)
  return [d.mean(),*np.quantile(sums[draw].sum(1)/rng,[.025,.975]),int((sums>0).sum())]
 a=z['result'].astype(float)*100; assert a.shape==(len(z['mode']),14179,4);np.testing.assert_allclose(a[0,:,:2],ref['N'][:,:2].astype(float)*100,atol=.0001,rtol=0)
 rows=['| Chế độ | mAP | P100 | mAP200 | P200 | Δ mAP so Z [95%] | Lớp tăng | Chính trừ hàng [95%] | Giây |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for i,mode in enumerate(z['mode']):
  x=stat(a[i,:,0]-a[0,:,0]);u=stat(a[1,:,0]-a[i,:,0]);m=a[i].mean(0);rows.append('| '+str(mode)+' | '+' | '.join('%.4f'%v for v in m)+' | %.3f [%.3f, %.3f] | %d | '%tuple(x)+'%.3f [%.3f, %.3f] | '%tuple(u[:3])+'%.1f |'%z['times'][i]);
 rows+=['',f"Sketchy Ext‑1. Kaggle {z['gpu']} GPU {z['dev']}. 14.179 truy vấn trên 17.100 ảnh, ghép cặp 25 lớp, 5.000 mẫu seed 42. Gallery cố định. CI mô tả thăm dò, chưa hiệu chỉnh đa kiểm định. Sai lệch tối đa với evaluator mẫu {z['errors'].max():.3g}. Thời gian gồm tính đặc trưng từ CLS và đánh giá.",'','SHA256 '+sha(f)]
 print('\n'.join(rows));(f.parent/(tag+'-results.md')).write_text('\n'.join(rows)+'\n',encoding='utf8')
if __name__=='__main__':
 for x in sys.argv[1:]:report(x)
