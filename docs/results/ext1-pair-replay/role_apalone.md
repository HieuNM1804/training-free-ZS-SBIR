# Truy vấn gốc có thực sự giúp ghép cặp trên lỗi gây mất AP?

19/12/2026 · `research/positional-null-quotient`, `4922e206` · Ext‑1 phát triển · [Kế hoạch](role_apalone-plan.md) · [Kaggle T4](../../../experiments/ext1_pair_replay/role_apalone.py) · [Đối chiếu](../../../experiments/ext1_pair_replay/role_apalone_report.py) · [Bảng](role_apalone.txt) · [Thiết kế lấy mẫu](role_apmatch.md).

Dùng lại đúng cặp và người đối chứng, kiểm tra đủ hai seed, từng lớp, từng nhóm hạng và phương pháp. Gọi m là hiệu điểm của truy vấn gốc cho photo đúng trừ photo sai, t là hiệu tương ứng từ sketch lớp photo sai. Có m ≤ 0 trên một lỗi nghiêm hoặc hòa. Do đó m − t > 0 kéo theo −t > 0. Đánh giá ghép sau khi chọn lỗi sẽ thiên lệch về sketch thứ hai. Đối chứng bỏ q kiểm tra độ lớn của thiên lệch này. Hòa tính nửa.

| Điểm | Ghép (%) | Chỉ sketch lớp ảnh sai (%) | Chênh điểm phần trăm [CI95] | Chỉ sketch khác nguồn lớp đúng (%) |
|---|---:|---:|---:|---:|
| R |86,33|95,42|−9,09 [−9,96, −8,31]|77,61|
| z |82,60|95,19|−12,59 [−14,27, −11,13]|80,62|
| log z |89,07|95,19|−6,12 [−6,65, −5,58]|80,62|

Lỗi có hiệu điểm thô dương nhưng hòa sau đổi thang float32 chiếm 0,00021% mất AP ở R và 0,18680% ở z. Tổng trọng số hòa trong evaluator lần lượt là 0,00037% và 0,37241%. CI95 ghép cụm 25 lớp, 5.000 lần seed 42, điều kiện trên gallery và mẫu đối chứng. Các tỷ lệ dùng trọng số mất AP, không phải điểm mAP có thể tăng. Kết luận này áp dụng cho mẫu đã chọn lỗi một chiều, không phủ định [kết quả chọn đối xứng](role_pairrecover.md). Không dùng nhãn hoặc sketch bổ sung khi truy hồi.
