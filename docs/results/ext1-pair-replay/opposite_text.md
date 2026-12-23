# Không đủ bằng chứng cho cơ chế đối xứng giữa hai miền

18/12/2026 · Ext‑1 phát triển · research/opposite-text-consistency trên e04f01ef · T4. [Giả thuyết](opposite_text-plan.md) · [GPU](../../../experiments/ext1_pair_replay/opposite_text.py) · [Đầu ra](opposite_text.npz) · [CPU](../../../experiments/ext1_pair_replay/opposite_text_report.py) · [Số liệu](opposite_text.txt)

Trong từng nhóm O và E, mỗi từ được so với nội suy của hai từ kề nhau theo logit. Tín hiệu là phần dư logit của từ trong ảnh nguồn ở miền kia trừ mức nền trên lớp khác, nhân với dấu phần dư mức phù hợp với các từ còn lại của ảnh. Độ phù hợp đo bằng trung bình cosine của các tên khác, tính trên template của miền gốc hoặc miền đích, cân theo p. Thống kê dương nếu các từ được dự đoán phù hợp hơn có bằng chứng mục tiêu cao hơn. Tách thêm đích là chênh với các ảnh cùng lớp khác nguồn. Đây là đơn vị logit, không phải mAP.

| Đầu vào | Nhóm | Đích trừ khác lớp, dùng template đối diện | Lợi so với template hiện tại | Đích trừ cùng lớp, dùng template đối diện |
|---|---|---:|---:|---:|
| Sketch | Toàn bộ |+0,0766 [−0,0248, 0,1699]|+0,0613 [0,0202, 0,1013]|+0,0166 [−0,0205, 0,0498]|
| Photo | Toàn bộ |+0,1177 [0,0137, 0,2177]|+0,0290 [−0,0268, 0,0743]|−0,0337 [−0,0518, −0,0165]|
| Sketch | E |+0,1183 [0,0683, 0,1672]|+0,0489 [0,0220, 0,0762]|+0,0624 [0,0444, 0,0831]|
| Photo | E |+0,1185 [0,0288, 0,1923]|+0,0347 [−0,0240, 0,0774]|−0,0129 [−0,0172, −0,0089]|

**Loại cơ chế đối xứng.** Cận dưới trên sketch không dương ở toàn bộ. E gồm 32.520 từ đơn ngoài 601 tên. Trên E, hướng sketch sang photo có lợi thế dự báo phần riêng của nguồn so với dùng template gốc ở cả 25 lớp. Hướng ngược lại không có lợi thế này. Vì E vẫn được chọn theo quan hệ với O và p còn dùng cả hai nhóm, không lấy ngay kết quả phân nhóm làm căn cứ chạy thuật toán trên E. Cần kiểm tra bằng đối chứng không phụ thuộc O.

Chỉ đo những tọa độ có hàng xóm ở cả hai phía. Khối lượng trung bình được đo là 70,92% với sketch và 52,30% với photo. Nội suy loại một quan hệ tuyến tính cục bộ, chưa loại được độ cong. Khoảng bootstrap 25 lớp, 5.000 lần seed 42, dùng mọi sketch và 2.500 photo có bản vẽ tương ứng. Không có nhãn trong descriptor.
