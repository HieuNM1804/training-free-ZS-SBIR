# Tổn thất AP nào lặp lại giữa các bản vẽ cùng nguồn?

18/12/2026 · Sketchy Ext‑1 phát triển · research/patch-tangent-readout trên e04f01ef · T4 · [Kế hoạch](role_anova-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_anova.py) · [Đối chứng CPU](../../../experiments/ext1_pair_replay/check_role_anova.py) · [Số liệu](role_anova.npz) · [Bảng](role_anova.txt)

Với sketch q, ảnh đúng p và ảnh sai n, đặt H(q,p,n) = 1[r(q,n) < r(q,p)] / √r(q,p), hạng bắt đầu ở 1. Với p cố định, tổng bình phương trên n là số ảnh sai đứng trước p chia cho hạng của p. Lấy trung bình trên p cho đúng 1 − AP. Đầu vào và thứ tự của evaluator được giữ nguyên.

Phân rã H thành trung bình lớp, độ lệch của trung bình từng nguồn so với trung bình lớp, và độ lệch từng bản vẽ quanh trung bình nguồn. Mỗi sketch có cùng trọng số. Tiếp tục lấy trung bình và phần dư theo p và n. Ba phép chiếu trên các trục khác nhau giao hoán và các thành phần trực giao. Tổng 12 bình phương chuẩn sau chuẩn hóa khôi phục mức mất AP.

| Biểu diễn | mAP | Chung trong lớp | Giữa nguồn | Trong nguồn | Tỷ trọng trong nguồn với CI95 |
|---|---:|---:|---:|---:|---:|
| B1 |68,80|6,83|6,47|17,90|57,39% [54,17, 61,12]|
| R |72,53|5,57|5,68|16,22|59,04% [56,48, 61,91]|
| z |78,01|3,88|4,64|13,46|61,24% [56,77, 66,22]|

So B1, z tăng 9,21 [5,61, 13,25] điểm, trong đó 4,44 [2,85, 6,29] đến từ giảm phần trong nguồn. Có thể giảm chi phí tuyệt đối trong khi tỷ trọng tăng. [Kiểm tra kích thước nhóm](role_groupnull.md) là cần thiết trước khi diễn giải. Các phần này phụ thuộc cả độ thưa của lỗi và trọng số theo hạng. Không thể coi chúng là số điểm có thể lấy lại bằng sửa một cơ chế.

Tệp đối chiếu không có ở lần chạy GPU đầu. Lần sau dùng [AP đã lưu](role_anova_ref.npz) chỉ để xác minh sau chấm, SHA256 kiểm trong mã. Sai số AP từng truy vấn tối đa 2,01 × 10⁻⁷. Đối chứng CPU kiểm 180 bảng hạng và 2.160 thành phần. CI bootstrap 25 lớp 5.000 lần seed 42.
