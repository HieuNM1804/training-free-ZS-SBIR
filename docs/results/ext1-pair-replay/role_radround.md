# Có thể quy tổn thất AP cho riêng ảnh đúng hay sai lớp không?

23/12/2026 · `research/visual-direction-calibration` từ `4922e206` · Ext‑1 phát triển, 2 T4. [Thiết kế](role_radscale-plan.md) · [Đối chứng trước](role_radcause.md) · [Mã](../../../experiments/ext1_pair_replay/role_bradround.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_radround_report.py) · [Bảng](role_radround.txt).

**Không thể quy ổn định cho một nhóm ảnh.** Sau can thiệp đổi thứ tự tên, áp dụng phép biến đổi affine tăng nghiêm ngặt cho điểm photo trong từng truy vấn. Giữ nguyên thứ tự và AP ở hai đầu. Chỉ ở bước chẩn đoán mới thay riêng điểm ảnh đúng và sai lớp. Hiệu giữa hai phần đóng góp AP được tính theo cùng quy ước ở cả ba hàng.

| Thang điểm mới | W₀, đúng trừ sai | Z, đúng trừ sai | Chênh Z trừ W₀ [CI95] |
|---|---:|---:|---:|
| Gốc |+7,159|−5,684|−12,843 [−15,521, −10,193]|
| Khớp trung bình |+4,575|−4,031|−8,606 [−11,128, −6,098]|
| Khớp trung bình và độ lệch chuẩn |+1,042|+1,777|+0,734 [−0,975, 2,505]|

Tổng thay đổi vẫn là −6,867 W₀ và −9,549 Z. Thống kê theo 25 lớp ghép, 5.000 lần seed 42. Quan sát 25/25 lớp ở thang gốc chưa đủ cho kết luận cơ chế. Ưu tiên đo cặp ảnh đảo hạng trực tiếp.

Lần chạy đầu chuyển sang float64 quá sớm, làm tách điểm đồng hạng khi so với phép cộng 1 chia 2 trong float32 của evaluator. Loại lượt này. Lần sửa giữ làm tròn float32 gốc trước khi đổi thang đo, kiểm tra AP từng truy vấn ở cả hai đầu và sau từng biến đổi. Không dùng bước kiểm tra trong thuật toán truy hồi.
