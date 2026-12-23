# Hai sketch chọn cùng photo sau khi mở rộng khỏi hướng chính

[Đề cương](mass_schur-plan.md) · [GPU](../../../experiments/ext1_pair_replay/mass_schur.py) · [Dữ liệu](mass_schur.npz) · [CPU](../../../experiments/ext1_pair_replay/mass_schur_report.py) · [Bảng](mass_schur.txt)

17/12/2026. `research/conditional-patch-moment` nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, T4, Ext‑1 phát triển. Với hướng fixed-prefix f, tách moment C thành B=(Cf)(Cf)ᵀ/(fᵀCf) và E=C−B. E triệt tiêu f trước khi lấy căn, sai số tương đối tối đa 4,42 × 10⁻¹⁶. So các thứ hạng của B và C. Bootstrap ghép 25 lớp 5.000 lần, seed 42. Không thay dữ liệu.

| Đổi từ B sang C | Δ mAP | Δ chọn đúng nguồn, điểm % | Δ hai sketch cùng chọn một photo, điểm % |
|---|---:|---:|---:|
| Không căn | +0,789 [0,311, 1,251] | −0,324 [−0,532, −0,132] | +1,164 [0,800, 1,580] |
| Căn có dấu | +0,874 [0,303, 1,410] | −0,446 [−0,666, −0,234] | +1,664 [1,226, 2,136] |

Đo hậu nghiệm bằng thứ hạng chính thức. Nếu w là xác suất từng sketch chọn đúng và r là xác suất cả hai đúng, tỷ lệ chọn cùng photo là 2(w−r), tỷ lệ đổi chéo là 1−2w+r. Căn có dấu cho Δ cả hai đúng −1,278 và Δ đổi chéo −0,386. Chọn cùng photo tăng ở 23/25 lớp ở cả hai cách đọc. Đây là thay đổi ròng. Chưa biết nguồn nào được ưu tiên ở các chuyển đổi cụ thể. [Dấu phản ứng](mass_sign.md) không giải thích được phần lớn suy giảm. Hai cách đọc dùng cùng dữ liệu.
