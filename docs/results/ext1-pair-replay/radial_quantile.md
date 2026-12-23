# Không định danh được đóng góp của độ lệch trong lớp từ thứ hạng

[Phân rã theo thứ hạng](radial_crossing.md) cho thấy 2,931 trong 3,367 điểm tăng liên quan tới ảnh sai thường gây nhầm ở các lớp khác.

18/12/2026, `research/radial-patch-moment` trên `e04f01ef`, Tesla T4. [Kế hoạch](radial_quantile-plan.md) · [Mã](../../../experiments/ext1_pair_replay/radial_quantile.py) · [Kết quả](radial_quantile.txt) · [Tái lập](../../../experiments/ext1_pair_replay/radial_quantile_report.py) · [Dữ liệu](radial_quantile.npz)

Cố định đúng thứ hạng gốc. Hai phép biến đổi đơn điệu khác nhau cho cùng AP ở cả F và R, sai số dưới 1,79 × 10⁻⁷ so evaluator chính thức. Mọi photo đều giữ nguyên. Ba phần cộng lại vẫn cho mức tăng 3,367 mAP.

| Hệ đơn vị | Tâm lớp | Phần dư ảnh đúng | Phần dư ảnh sai | Tổng phần dư, khoảng 95% |
|---|---:|---:|---:|---:|
| Phân vị đều | +4,197 | −1,796 | +0,965 | −0,831 [−2,389, 0,639] |
| Phân vị chuẩn | +1,649 | +0,349 | +1,369 | +1,718 [1,026, 2,431] |

Không giữ kết luận tâm lớp chiếm ưu thế hay độ lệch trong lớp làm mất điểm. Hiệu giữa hai cách ước lượng đóng góp của tâm đạt 2,549 [1,367, 3,744] dù thứ hạng giống hệt nhau. Các phép thay thành phần này chỉ có nghĩa trong hệ đơn vị đã nêu. Dùng trực tiếp số đảo hạng cho các câu hỏi kế tiếp.
