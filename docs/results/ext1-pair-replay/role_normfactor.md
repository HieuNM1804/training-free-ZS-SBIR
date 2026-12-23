# Vì sao độ dài vector có thể tăng mAP trong khi không giúp phân biệt ảnh nguồn?

18/12/2026 · `research/cls-recipient-contrast` · `4922e206` · T4 · Ext‑1. [Đối chứng L2](role_euclidread.md) · [Kế hoạch 1](role_normfactor-plan.md) · [GPU 1](../../../experiments/ext1_pair_replay/role_normfactor.py) · [CPU 1](../../../experiments/ext1_pair_replay/role_normfactor_report.py) · [Bảng 1](role_normfactor.txt) · [Kế hoạch 2](role_normsign-plan.md) · [GPU 2](../../../experiments/ext1_pair_replay/role_normsign.py) · [CPU 2](../../../experiments/ext1_pair_replay/role_normsign_report.py) · [Bảng 2](role_normsign.txt).

Trên cùng một tập hướng cố định, tách log chuẩn photo thành trung bình lớp A và phần còn lại D. Trung bình hai thứ tự thêm A và D. Khi thêm D, lại lấy trung bình hai thứ tự thay đổi photo đúng P và photo sai N. Hiệu đo theo mAP, ghép cặp 25 lớp truy vấn với gallery cố định, 5.000 lượt seed 42. Nhãn dùng sau khi trích xuất, tuyệt đối không dùng các trạng thái có nhãn để truy hồi.

| Đầu đọc | A | D | D trên P | D trên N |
|---|---:|---:|---:|---:|
| Tuyến tính |−3,282|−7,834|+1,537 [0,851, 2,217]|−9,371 [−11,388, −7,464]|
| z |+0,681|+3,081|−0,518 [−0,755, −0,310]|+3,599 [2,920, 4,368]|

N dương ở 25/25 lớp với z, âm ở 25/25 với phép chiếu tuyến tính. Kết quả đúng cả khi có và không có A. Ảnh đúng mất điểm ở 23 lớp với z. D tác động lên tỷ lệ thắng nguồn của z −0,888 [−1,748, 0,020] điểm phần trăm. Hệ số của một photo áp dụng cho mọi truy vấn. Tăng AP chủ yếu nhờ tránh ảnh sai không chứng minh photo có chuẩn cao là ảnh điển hình của đúng lớp. Sai lệch AP tối đa 0,00068 với [mốc gốc](role_euclidread.txt) và dưới 0,000001 khi tính lại bốn đầu mút của bước 1 ở bước 2. Không cộng mức thay đổi này vào z.
