from score_fixed import *
from pathlib import Path
import csv
reports=read(D/'result.json');d=D.parent
splits=list(reports);assert splits==['sketchy_1','sketchy_2','tuberlin']
S={k:np.mean([reports[t]['map'][k]['mean'] for t in splits[:2]]) for k in modes}
M={k:np.mean([reports[t]['map'][k]['mean'] for t in splits]) for k in modes}
for s in splits:
 assert reports[s]==assess(s)
interval=lambda a:'%.3f [%.3f · %.3f]'%(a['mean'],*a['ci'])
sensitivity=read(d/'sensitivity.json')
labels=['Ext‑1','Ext‑2','TU‑Berlin']
lines=['# P117 · Cắt đường cộng attention phía photo có chuyển giao?','',f"**P01 đạt M = {M['P01']:.3f}.** Chênh {M['P01']-M['Qproj']:+.3f} so với Qproj, {M['P01']-M['FP']:+.3f} so với FP. Trên Ext‑1, P01 kém đối chứng tráo vị trí 0,026 điểm. Chưa chứng minh vị trí patch giải thích mức tăng. Đo chuyển giao thăm dò theo yêu cầu, không coi là chọn phương pháp cuối. P116b được định trước riêng trên Ext‑1.",'','## mAP [CI95]','', '|Cấu hình|Ext‑1 @all|Ext‑2 @200|TU @all|S|M|','|---|---:|---:|---:|---:|---:|']
for k in modes:lines.append('|'+k+'|'+''.join(interval(reports[s]['map'][k])+'|' for s in splits)+f'{S[k]:.3f}|{M[k]:.3f}|')
lines+=['','S là trung bình hai cột Sketchy. M là trung bình ba cột. Hai split Sketchy có lớp chung, không coi độc lập.','', '## Precision [CI95]','','|Cấu hình|Ext‑1 @100|Ext‑2 @200|TU @100|','|---|---:|---:|---:|']
for k in modes:lines.append('|'+k+'|'+''.join(interval(reports[s]['precision'][k])+'|' for s in splits))
lines+=['','## P01 trừ từng đối chứng','','|Tập|Mốc|ΔmAP [CI95]|Lớp ↑/↓|Truy vấn ↑/↓|Bỏ một lớp|Cặp sửa / hỏng|Đúng vào / ra 200|','|---|---|---:|---:|---:|---:|---:|---:|']
for s,label in zip(splits,labels):
 for k,t in reports[s]['diff'].items():
  v=sensitivity[s][k];p=t['pairs'];lines.append('|%s|%s|%s|%d/%d|%d/%d|[%.3f · %.3f]|%d / %d|%d / %d|'%(label,k,interval(t),t['up'],t['down'],v['up'],v['down'],*v['loo'],*p))
lines+=['','Cặp ảnh đúng và sai được đếm trên toàn bảng theo thứ tự KD. Thành viên top 200 được tính riêng. Chênh lệch AP ghép từng truy vấn, lấy lại mẫu 10.000 lần theo lớp, seed 42, khoảng phân vị. Các cột mAP dùng thang 100.','', '## Thời gian và tài nguyên','','|Tập|Toàn lượt (s)|Mở worker và lập chỉ mục (s)|Đỉnh lúc lập chỉ mục (MiB)|p50 / p95 mỗi truy vấn (ms)|','|---|---:|---:|---:|---:|']
for s,label in zip(splits[1:],labels[1:]):lines.append('|%s|%.2f|%.2f|%.1f|%.2f / %.2f|'%(label,*sensitivity[s]['cost']))
lines+=['','Độ trễ đo cho cả năm cách đọc, gồm gửi và nhận qua pipe. Chưa đo P01 độc lập.','', (d/'protocol.md').read_text('utf8')]
(d/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
