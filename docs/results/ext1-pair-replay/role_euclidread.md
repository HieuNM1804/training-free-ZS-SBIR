# Cùng một phép chuẩn hóa, hiệu ứng trái chiều trên toàn Ext‑1

18/12/2026 · `research/cls-recipient-contrast` · `4922e206` · T4 · [Kế hoạch](role_euclidread-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_euclidread.py) · [CPU](../../../experiments/ext1_pair_replay/role_euclidread_report.py) · [Dữ liệu](role_euclidread.npz) · [Bảng](role_euclidread.txt) · [Tách hình học](role_donorpolar.md).

Giữ 14.179 sketch, 17.100 photo và cùng từ vựng, prior, ảnh RGB, mô hình, evaluator. Biểu diễn tuyến tính lấy các logit trừ kỳ vọng trên từ rồi nhân căn prior. z lấy posterior chia căn prior, cùng một hằng số dương. L2 chỉ tác động thứ hạng qua chuẩn photo trong số thực. Thứ tự tuyến tính trước L2 tương đương đầu đọc L, sai lệch thực nghiệm 0,0012 mAP do làm tròn. Cách phân chia hai phía của tích vô hướng khác căn trị kỳ dị ở lần thử trước.

| Biểu diễn | Trước L2 | Sau L2 | Δ mAP [CI95] | Lớp tăng | Δ thắng ảnh nguồn [CI95] |
|---|---:|---:|---:|---:|---:|
| Tuyến tính |41,721|52,838|+11,116 [8,093, 14,163]|23/25|+2,246 [1,715, 2,775]|
| z |78,014|74,252|−3,762 [−5,262, −2,408]|3/25|+0,883 [−0,024, 1,745]|

Tương tác −14,878 [−18,473, −11,470], 5.000 bootstrap lớp seed 42. Loại chuẩn hóa L2 cho z. Lợi ích trước phép mũ không thể chuyển thẳng sang posterior. Đây là kiểm tra cơ chế, không phải ứng viên mới.
