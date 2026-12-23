# Giảm khoảng cách giữa hai tâm có giúp xếp hạng không?

18/12/2026 · research/isolated-word-response tại 4922e206 · Kaggle T4 · Ext‑1 phát triển. Cùng CLIP B/32, RGB, 14.179 sketch và 17.100 photo. Tất cả bản trùng giữ nguyên. [Kế hoạch](role_wordbias-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_wordbias.py) · [CPU](../../../experiments/ext1_pair_replay/role_wordbias_report.py) · [Gram và AP](role_wordbias.npz) · [Bảng](role_wordbias.txt)

Đối chứng theo nguyên lý contextual calibration của Zhao và cộng sự, Calibrate Before Use, ICML 2021. Dùng một CLS cô lập u của checkpoint thay cho đầu vào không có nội dung. Chỉ cần tính một lần. Trừ 100 uᵀt khỏi logit từng từ trước khi áp dụng cùng [z](refine_measure.md). Không thay đổi ảnh hay dùng gallery khi mã hóa. CI95 ghép 25 lớp 5.000 lần, seed 42.

| Miền được trừ | mAP | Δ so z [CI95] | Lớp tăng | mAP@200 phụ |
|---|---:|---:|---:|---:|
| Gốc |78,014| | |81,106|
| Sketch |77,747|−0,266 [−1,761, 1,196]|14|81,650|
| Photo |78,546|+0,532 [−0,453, 1,865]|11|81,556|
| Cả hai |77,545|−0,469 [−2,727, 2,191]|9|80,739|

Tích vô hướng trung bình giữa các tâm khác lớp trong không gian logit trừ trung bình theo từ và nhân căn prior giảm 32,14% ở sketch, 39,83% ở photo. Phân tích bổ sung cho thấy bình phương khoảng cách tâm hai miền giảm 1,4435 xuống 0,9643. Hiệu bình phương khoảng cách khác lớp trừ cùng lớp vẫn bằng 1,78828. Tịnh tiến mọi tâm trong một miền cùng lượng bảo toàn hiệu này khi lấy trung bình đều và cũng bảo toàn phần sai khác đã trừ tâm. Không có bằng chứng cải thiện AP ổn định. Loại, kể cả đối chứng riêng photo. Không suy rộng sang mọi cách căn chỉnh.
