from pathlib import Path
import sys,time,subprocess as sp,csv,json,os
from access import get,remote
r=Path(__file__).resolve().parent
for i,key in [(281,'latent281a'),(282,'polar282a'),(283,'loo283a'),(284,'num284b')]:
 a=r/f'P{i}'
 for k in (0,1):
  p=a/key/str(k); f=p/f'checks{i}.json'
  if not (p/'checksums.json').exists() or f.exists():continue
  get(f'/kaggle/working/{key}/{k}/'+f.name,f)
 if len(list(a.glob('*/*/checksums.json')))!=2:continue
 proc=sp.run([sys.executable,'-X','utf8',str(a/f'report{i}.py')],capture_output=True,encoding='utf8');assert not proc.returncode,proc.stderr[-480:]
 tb=list(csv.DictReader((a/'scores.csv').open(encoding='utf-8-sig')));print('P'+str(i))
 lines=[(a/'plan.md').read_text(encoding='utf-8-sig').strip(),'','## Thăm dò trên toàn gallery, 40 sketch mỗi lớp','','|Split|Phép đọc|mAP|Δ Route|CI 95% cụm lớp|P|Ảnh đúng vào / ra top 200 mỗi truy vấn|','|---|---|---:|---:|---|---:|---|']
 for t in tb:
  v={n:float(x) if n!='role' else x for n,x in t.items()};s='|{split:.0f}|{role}|{mAP:.3f}|{delta:+.3f}|{lo:.3f} tới {hi:.3f}|{P:.2f}|{new:.2f} / {gone:.2f}|'.format(**v);lines.append(s);print(s)
 reject=any(float(tb[j]['lo'])<=0 for j in [2,9]) or sum(float(tb[j]['delta'])for j in [2,9])<3
 lines+=['','Loại theo ngưỡng đã ghi. Không chọn lại một đối chứng làm ứng viên.' if reject else 'Cần kiểm tra đối chứng trước khi chọn ứng viên.','Xem [bảng số](scores.csv) và [thời gian](runtime.csv). Dùng AP@all và P@100 cho Ext-1, AP@200 và P@200 cho Ext-2. Không dùng TU-Berlin.']
 (a/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
for fn in ('progress80','audit238_284'):
 s=sp.run([sys.executable,'-X','utf8',str(r/(fn+'.py'))],capture_output=True,encoding='utf8');print(s.stderr[-280:] or s.stdout[-155:])
