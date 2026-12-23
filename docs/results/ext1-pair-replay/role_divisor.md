# Độ dịch chung của LayerNorm tác động lên hai đầu đọc khác nhau

23/12/2026 · `research/last-affine-factors` trên `4922e206` · Sketchy Ext‑1 phát triển · hai Tesla T4 · [Kế hoạch](role_divisor-plan.md) · [Mã GPU 0](../../../experiments/ext1_pair_replay/role_bdivisor.py) · [GPU 1](../../../experiments/ext1_pair_replay/role_ndivisor.py) · [CPU](../../../experiments/ext1_pair_replay/role_divisor_report.py) · [Bảng](role_divisor.txt) · [B1 và W₀](role_bdivisor.npz) · [Z](role_ndivisor.npz)

Giữ sketch nguyên bản. Đặt x = γcP, b = βP ở photo. Chấm bốn trạng thái (x + i b)/‖x + j b‖, i và j nhị phân. Lấy trung bình hiệu ứng biên theo hai thứ tự thay, bootstrap ghép 25 lớp 5.000 lần seed 42, giữ đủ 14.179 sketch và 17.100 photo. Sau khi sửa cách chia lô chuẩn hóa, từng vector ở hai đầu mút khớp cache. Mỗi AP, P@100 và AUC nguồn ở hai đầu mút khớp [bảng theo miền](role_domainbeta.md).

| Hệ | Tác động qua tử | Tác động qua chuẩn L2 | Tổng phục hồi |
|---|---:|---:|---:|
| B1 |−0,027|+0,388|+0,361|
| W₀ |+6,904|+0,154|+7,058|
| Z |+10,016|+0,424|+10,441|

Với B1, yᵀb là hằng số cho một truy vấn. Khi giữ mẫu, sự khác nhau giữa các photo trong thay đổi điểm chỉ do nghịch đảo độ dài. Với W₀ và Z, b cộng mức khác nhau cho từng tên trước softmax. Hệ số ở mẫu L2 không giải thích được phần lớn mức phục hồi. CI95% cho tác động qua tử là [4,686, 9,586] trên W₀ và [6,913, 13,272] trên Z.

Tách tiếp log điểm thành log tổng có trọng số sketch và log tổng chuẩn hóa photo sau khi trừ trung bình logit theo tên. Tương tác +17,019 điểm W₀ và +27,475 Z. Phân rã này phụ thuộc cách chọn gốc logit. Không coi tương tác là mức tăng có thể khai thác. Sai khác mAP giữa phép tính log và evaluator dưới 0,000030 điểm ở hai đầu mút. Các trạng thái lai chỉ dùng chẩn đoán. Không có cải thiện mới so với CLIP gốc.
