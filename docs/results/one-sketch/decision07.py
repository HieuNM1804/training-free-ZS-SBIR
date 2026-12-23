from pathlib import Path as P
import json,numpy as np
r=P('docs/results/one-sketch');a=r/'sq_go07';d=P('../spatial-word-dependence')/r;b=d/'sq_go06r'
u=np.load(a/'paired.npz');m=list(u['modes']);x=np.array(json.loads((a/'entered_left.json').read_text()));z=json.loads((a/'contrasts.json').read_text());k=m.index('scramble');j=m.index('white');h=x[:,:3].sum((0,1));q=z['white'];passed=q['lo']>0 and all(z[mode]['scramble_minus_control']>0 for mode in ['raw','centroid','rand_ref']);
t=f"""# P07 | Kiểm tra thị giác giữa các ảnh đứng cạnh nhau

500 sketch phát triển P04–06. Xét cặp không giao nhau trong top 1.000 của sym. So sánh hoán vị patch với ảnh trắng: {q['scramble_minus_control']:+.4f} cặp sửa ròng/truy vấn, khoảng 95% bootstrap theo lớp [{q['lo']:+.4f}, {q['hi']:+.4f}]. {'Qua chẩn đoán, chưa đủ bằng chứng mới.' if passed else 'Không vượt tiêu chí P07; loại diễn giải đặc thù bố cục.'}

| Tín hiệu | mAP@all | Sửa | Phá | 1–180 | 181–220 | 221–1000 | Sau 1000 |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for i,name in enumerate(m):
 row=z[name];t+=f"| {name} | {row['ap']:.4f} | {h[i,2]} | {h[i,3]} | "+' | '.join(map(str,row['net_by_zone']))+' |\n'
t+='\nSửa và phá đo trong 1.000 vị trí đầu; bốn cột cuối là chênh sửa trừ phá của từng vùng. mAP đo nhánh đứng riêng. Số cặp không phải mAP sau khi kết hợp. Không dùng kết quả này để kết luận về toàn split hoặc chuyển giao.\n';print(t);(r/'decision07.md').write_text(t,encoding='utf8')
