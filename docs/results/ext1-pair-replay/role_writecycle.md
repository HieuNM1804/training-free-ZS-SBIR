# Kiểm tra lại bằng thay thế trực tiếp ở MLP cuối

18/12/2026 · `research/cls-recipient-contrast` · `4922e206` · Kaggle Tesla T4 · chỉ Ext‑1 phát triển. [Kế hoạch](role_writecycle-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_writecycle.py) · [CPU](../../../experiments/ext1_pair_replay/role_writecycle_report.py) · [Dữ liệu](role_writecycle.npz) · [Bảng](role_writecycle.txt) · [Tách thành phần](role_recipient.md) · [Xóa](role_reciprocalread.md).

Gọi B là đầu ra MLP trung bình của 49 patch, S là đầu ra MLP của CLS trừ B. Với mỗi miền, lấy một chu trình ngẫu nhiên của ảnh cùng miền, không dùng nhãn. Thay B, S hoặc cả hai từ cùng ảnh cho, giữ nguyên phần còn lại. Tính lại z trên toàn bộ 31.279 ảnh. Đây là can thiệp chẩn đoán nhiều ảnh, không phải cách trích xuất khi truy hồi.

| Can thiệp | mAP seed 42 | mAP seed 43 | Mức mất mAP trung bình [CI95] | Mức mất thắng nguồn [CI95] |
|---|---:|---:|---:|---:|
| Gốc |78,014|78,014|0|0|
| Thay B |77,373|77,371|0,642 [0,299, 1,002]|0,160 [−0,047, 0,377]|
| Thay S |75,282|75,430|2,658 [1,200, 4,156]|0,622 [0,057, 1,267]|
| Thay cả hai |75,904|76,014|2,055 [0,665, 3,467]|0,560 [0,068, 1,123]|

Tương tác là gốc cộng thay cả hai trừ hai phép thay riêng. Với can thiệp xóa, tương tác đạt 31,446. Thay bằng tín hiệu thật cho 1,245 [0,912, 1,653], thấp hơn 30,201 [24,251, 36,444]. Thông tin riêng của ảnh trong B có ích nhỏ và nhất quán. Xóa B ngầm thay đổi điểm gốc của phần còn lại, không chứng minh B mang 28 điểm thông tin về nội dung. Vì S chứa −B theo định nghĩa, thay cả hai cùng ảnh còn khôi phục phép triệt tiêu đại số. Không quy 1,245 điểm cho một tương tác thần kinh đã nhận diện được.

Bootstrap ghép theo 25 lớp, 5.000 lượt seed 42, giữ gallery cố định. Khoảng tin cậy của kết quả trung bình điều kiện trên hai chu trình. Riêng seed 42, CI95 ảnh nguồn của S còn chứa 0. Không suy ra đặc trưng hình dạng. Chẩn đoán chỉ dùng để bác bỏ một diễn giải về mức mất mAP, không tăng điểm phương pháp.
