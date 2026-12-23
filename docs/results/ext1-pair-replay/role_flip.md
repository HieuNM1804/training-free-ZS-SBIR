# Tác động của thứ tự tên sau khi bỏ co giãn

22/12/2026 · `research/polar-text-transfer` từ `4922e206` · hai Tesla T4 · Ext‑1 phát triển · [Kế hoạch](role_flip-plan.md) · [Thử nghiệm gốc](role_polar.md) · [GPU 0](../../../experiments/ext1_pair_replay/role_bflip.py) · [GPU 1](../../../experiments/ext1_pair_replay/role_nflip.py) · [CPU](../../../experiments/ext1_pair_replay/role_flip_report.py) · [Số liệu](role_flip.txt) · [B1 và W₀](role_bflip.npz) · [Z](role_nflip.npz)

Bổ sung thứ tự mới với dãy logit gốc. Lấy trung bình đóng góp biên theo hai thứ tự thay. Bootstrap theo 25 lớp 5.000 lượt seed 42.

| Hệ | Chỉ thay hạng | Phần hạng | Phần giá trị | Tổng hiệu |
|---|---:|---:|---:|---:|
| B1 phía sketch |69,329|+0,734|−0,176|+0,557|
| W₀ cả hai |70,745|−4,282|−2,307|−6,589|
| Z cả hai |69,803|−6,487|−1,715|−8,202|

Z có chênh lệch đóng góp hạng trừ giá trị −4,772 điểm [−6,631, −2,964]. W₀ có chênh −1,975 [−4,889, +0,802]. Không suy ra mức chênh chung cho mọi từ điển. Hai yếu tố tương tác −2,377 [−3,537, −1,257] trên Z. Phân rã chỉ giải thích sự suy giảm khi bỏ co giãn. Không quy toàn bộ lỗi retrieval ban đầu cho thứ tự tên.
