# Độ dài phải đi với đúng ảnh đến mức nào?

19/12/2026 · `research/photo-write-survival` trên `4922e206` · Kaggle T4 · Ext‑1 phát triển · [Kế hoạch](role_normperm-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_normperm.py) · [CPU](../../../experiments/ext1_pair_replay/role_normperm_report.py) · [Dữ liệu](role_normperm.npz) · [Bảng](role_normperm.txt).

Giữ nguyên hướng của vector từng ảnh và tất cả 17.100 photo. So sánh ba cách gán chuẩn cho cùng hướng. Đối chứng thứ hai dùng trung bình nhân trong lớp. Đối chứng thứ ba hoán đổi độ dài theo một chu trình trong mỗi lớp, lặp với seed 42–49. Nhãn chỉ dùng trong chẩn đoán. Thống kê ghép theo lớp truy vấn, giữ cố định gallery và tám phép hoán đổi. CI95 từ 5.000 lần bootstrap, seed 42.

| Cách đọc | Gốc | Cố định theo lớp | Hoán đổi | Gốc trừ cố định | Cố định trừ hoán đổi |
|---|---:|---:|---:|---:|---:|
| z |78,014|74,827|71,568|+3,187 [2,567, 3,876]|+3,259 [2,744, 3,835]|
| Tuyến tính |41,722|48,788|43,352|−7,066 [−8,870, −5,326]|+5,436 [4,294, 6,633]|

Mức giảm 6,446 mAP khi hoán đổi gồm cả tác hại của gán sai độ dài. Khi so gốc với cố định ở z, phần ảnh sai đóng góp +3,695 và ảnh đúng −0,507. Khi so gốc với hoán đổi, hai phần là +7,050 và −0,604. Phần ảnh sai dương ở 25/25 lớp theo cả hai đối chứng. Chưa có căn cứ gán toàn bộ hiệu ứng này cho nhận dạng đối tượng hay chuyển tập. [Phân rã AP](role_normfactor.md).
