"""Publish a descriptive Ext-1 worksheet from verified evaluator files only."""
from pathlib import Path
import numpy as np,json,csv,hashlib,sys
D=Path('ket-qua/anh-anh')/sys.argv[1]
get=lambda k:json.loads((D/(k+'.json')).read_bytes())
A=get('paired');V=get('validation');M=get('decision');L=get('loss_account');B=get('breadth');S=get('strict');k=S['contrast'].split()[0];key=k+'-FP'
assert V['N']==14179 and V['baseline_exact'] and hashlib.sha256((D/'visual.tgz').read_bytes()).hexdigest()==V['bundle']
T=[];emit=T.append
fmt=lambda v:f"{v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
emit('## Kết quả trên Sketchy Ext‑1\n')
emit('Giữ cả 17.100 photo RGB. Mỗi truy vấn nạp riêng một sketch. Cùng một ViT‑B/32 và cosine. Bootstrap ghép 25 lớp, 10.000 lần, seed 42. Bảng đầu dùng mAP thang 100.\n')
emit('|Đầu đọc|@all [CI95]|@200|P@100|\n|---|---:|---:|---:|')
for t in csv.DictReader((D/'metrics.csv').open()):
 x=[float(t[i]) for i in ['mAP','low','high','mAP200','P100']];emit(('|'+t['mode']+'|{:.3f} [{:.3f}, {:.3f}]|{:.3f}|{:.3f}|').format(*x))
emit('\n|So sánh|Δ@all [CI95]|Lớp ↑/↓|Sketch ↑/↓|Cặp sửa / hỏng|Đúng vào / ra 200|\n|---|---:|---:|---:|---:|---:|')
for name,v in A.items():
 if not (name.startswith(k+'-') or name.endswith('-FP') or name in ['FP-CLIP','Ncut-NP','P01add-P01']):continue
 m=v['ap'];t=v['transitions'];emit(f"|{name}|{fmt(m)}|{m['up']}/{m['down']}|{v['queries_up']}/{v['queries_down']}|{t['fixed']} / {t['broken']}|{t['entered200']} / {t['left200']}|")
emit('\n## Kiểm chứng và tổn thất\n')
a=L[key];q=A[key]['ap'];t=A[key]['transitions']
emit(f"{key} lấy lại {a['recovered']['mean']:.3f} điểm AP, thêm {a['new_errors']['mean']:.3f} điểm lỗi mới. Thay đổi trọng số của lỗi chung đóng góp {a['reweighted_shared']['mean']:+.3f} điểm. Bỏ lần lượt một lớp cho Δ trong [{q['loo'][0]:+.3f}, {q['loo'][1]:+.3f}].")
emit(f"\nSo sánh nghiêm ngặt loại hòa cho {S['strict_fixed']} cặp sửa và {S['strict_broken']} cặp hỏng. [Bảng chính](paired.json) luôn giữ thứ tự KD gốc. [Tách lỗi](loss_account.json) và [ngoài ảnh đúng đầu tiên](breadth.json).")
emit('\n|Bộ ba cố định|Δ biên cosine [CI95]|Δ biên chuẩn hóa [CI95]|\n|---|---:|---:|')
for r in ['FP','CLIP','Qproj']:
 c=M['contrasts'];emit(f"|{r}|{fmt(c[r+'_raw'])}|{fmt(c[r+'_standard'])}|")
dr=[a for s in V['shards'] for a in s['drift']];emax=max([abs(v) for j in dr for v in j['metrics_delta']]+[0]);mx=max([u['positions'] for j in dr for u in j['topk'].values()]+[0]);emit(f'\nCó {len(dr)} cảnh báo trong kiểm tra cô lập. Số vị trí thay đổi lớn nhất trong các cutoff đã ghi là {mx}. Độ lệch metric lớn nhất {emax:.3g}. Giữ nguyên cờ của bộ chấm. [Điều kiện đã khóa](plan.md) · [Quyết định](decision.json) · [Kiểm tra](validation.json) · [Toàn bộ so với từng phần](whole-vs-segments.json).')
emit('\nGói thực thi `visual.tgz` có SHA‑256 `'+V['bundle']+'`.')
(D/'tables.md').write_text('\n'.join(T)+'\n',encoding='utf8')
print(T[-3]);print(T[-10])
