from pathlib import Path as P
import json,numpy as np
r=P('docs/results/one-sketch');a=r/'sq_go06';b=r/'sq_go06r'
z=json.loads((a/'contrasts.json').read_text());data=np.load(a/'paired.npz');m=list(data['modes']);y=data['class_ids'];i=m.index('layout');j=m.index('sym');d=100*(data['ap_all'][:,i]-data['ap_all'][:,j]);loo=[d[y!=k].mean() for k in range(25)];f=z['flows'];t=z['contrasts']['sym'];h,u=z['segments_delta_pp'];txt=f"""# P06 — Bố cục sketch và từ dự đoán

500 sketch phát triển, 25 lớp, 17.100 photo. P06 dùng lại mẫu của P04 và P05 nên không xác nhận độc lập. Đối chiếu pilot06.md và pre.json. Bootstrap ghép 10.000 lần theo lớp, seed 42.

| Cách xếp | mAP@all | mAP@200 | P@100 | Ảnh đúng@200 |
|---|---:|---:|---:|---:|
"""
for k,name in enumerate(m):txt+='| '+name+' | '+' | '.join('%.4f'%(data[key][:,k].mean()*(1 if key=='hits200' else 100)) for key in ('ap_all','ap200','p100','hits200'))+' |\n'
txt+=f"""
Layout so với sym: {t[0]:+.4f} điểm [{t[1]:+.4f}, {t[2]:+.4f}], {t[3]:+.3f} ảnh. {t[4]} sketch tăng, {t[5]} giảm. Số lớp tăng/giảm: {t[6]}/{t[7]}. Bỏ từng lớp: từ {min(loo):+.4f} tới {max(loo):+.4f}. Số cặp đúng–sai được sửa {f['fixed']}, làm hỏng {f['broken']}. Ảnh đúng vào {f['in200']}, ra {f['out200']}. Đóng góp vào chênh AP toàn bảng từ vị trí ≤200 là {h:+.4f} điểm, phần sau là {u:+.4f} điểm. Phân rã dùng topk(N); topk(200) chấm riêng.
"""

if not z['rank_gate']:txt+='\nLoại: không vượt đồng thời các đối chứng đã đăng ký về AP và số ảnh đúng hoặc không đạt kiểm tra chênh lệch và số cặp. Không chỉnh hệ số hậu nghiệm.\n'
else:txt+='\nQua kiểm tra số học bước đầu, còn phải kiểm tra dự đoán riêng của cơ chế và tiền lệ.\n'
if (b/'verified.json').exists():
 v=json.loads((b/'verified.json').read_text());e,o=v['shared'],v['others'];txt+=f"""
Chạy lại với worker mới theo thứ tự đảo trừ sketch đầu: chênh lớn nhất AP, AP@200, P@100 và số ảnh đúng bằng 0. Tỷ lệ loại ảnh sai trong nhóm còn xuất hiện ở bản phá bố cục: {int(e[0])}/{int(e[1])} ({100*e[2]:.3f}%), nhóm còn lại {int(o[0])}/{int(o[1])} ({100*o[2]:.3f}%). So sánh mô tả gộp, không coi hai nhóm có cùng độ khó. Chưa đối chiếu vector điểm qua hai lần khởi động. Xem replay/plan.md và sq_go06r/verified.json.
"""
(r/'decision06.md').write_text(txt,encoding='utf8');print(txt)
