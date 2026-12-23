from pathlib import Path as P
import json,runpy,hashlib,numpy as np
r=P('docs/results/one-sketch');a=r/'sq_go07';d=P('../spatial-word-dependence')/r
if not (a/'contrasts.json').exists():raise SystemExit('No verified P07 results yet')
s=json.loads((a/'summary.json').read_text());z=json.loads((a/'contrasts.json').read_text());t=np.load(a/'paired.npz');p=np.load(d/'sq_go06/paired.npz');assert np.array_equal(p['sketches'],t['sketches'])
for file,h in s['code_sha256'].items():assert hashlib.sha256(P(file).read_bytes()).hexdigest()==h
runpy.run_path(str(r/'decision07.py'))
link='../.method-worktrees/residual-visual-pair-audit/docs/results/one-sketch';index=P('../../ket-qua/one-sketch-progress.md');txt=index.read_text(encoding='utf8')
if 'decision07.md' not in txt:index.write_text(txt+f'\nP07 [kết quả chẩn đoán]({link}/decision07.md) · [đối chứng]({link}/sq_go07/contrasts.json) · [kiểm tra một sketch]({link}/sq_go07/audit.json)\n',encoding='utf8')

with (r/'decision07.md').open('a',encoding='utf8') as out:out.write('\n\n**Giới hạn của phép so cặp.** Trong top 1.000, đối chiếu `sym` với chính nó đếm 4,520 đảo trên 41,877 cặp khác nhãn. `ranked` xếp theo điểm float32 đã cộng 1, chia 2 và chặn; `swap` so trên điểm thô. Biến đổi đơn điệu này có thể gom điểm thô khác nhau thành đồng hạng. Các cặp trên vì vậy không phải đảo do một cơ chế mới. Không kết luận nguyên nhân từ số sửa/phá tuyệt đối. P07 không vượt đối chứng đã đặt, không chọn ứng viên. Nếu kiểm tra lại, dùng chung thang điểm, tách hòa điểm của mốc, so riêng cặp có thứ tự nghiêm ngặt, kiểm tra `sym` tự đối chiếu phải có 0 đảo. Số liệu đã lưu không đủ khôi phục từng cặp; cần chấm lại trên Kaggle.\n')
