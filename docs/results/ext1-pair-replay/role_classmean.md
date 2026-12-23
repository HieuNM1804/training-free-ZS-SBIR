# Tách thiên lệch photo khỏi thông tin về lớp truy vấn

18/12/2026 · research/photo-output-normalization · e04f01ef · T4 · Ext‑1 phát triển · [Thiết kế phép chiếu](role_radialaxis-plan.md) · [Bảng](role_radialaxis.txt) · [Thiết kế kiểm soát nhãn](role_classmean-plan.md) · [Bảng](role_classmean.txt) · [GPU](../../../experiments/ext1_pair_replay/role_classmean.py) · [CPU](../../../experiments/ext1_pair_replay/role_classmean_report.py)

**Loại phép chiếu CLS cô lập.** Trên R, tương quan với ưu tiên trung bình 24 lớp chỉ 0,025. Chiếu trực giao sketch R theo hướng tạo từ tích ngoài CLS cô lập chỉ thay đổi mAP +0,000315 [−0,000373, 0,000899]. [Tín hiệu mạnh trên CLS](role_sharedwrite.md) đo hiệu ứng MLP. R nằm trước MLP và có cách gộp khác.

| Đối chứng Ext‑1 | mAP | P@100 | Phân biệt nguồn (%) |
|---|---:|---:|---:|
| R, một ảnh |72,526|78,078|62,376|
| Trừ trung bình 25 lớp |74,853|79,308|62,927|
| Như trên, loại ảnh nguồn của q |74,848|79,305|62,932|
| Trừ trung bình 24 lớp khác |76,368|80,502|62,550|

Ba hàng cuối chỉ để phân tích sau khi chấm R. Nếu m là trung bình 25 lớp và mᵧ là trung bình lớp đúng, trừ trung bình 24 lớp khác chính là trừ m rồi cộng (mᵧ−m)/24. Bình quân hai thứ tự, việc trừ m đóng góp +2,359 [1,604, 3,161] mAP và +0,548 điểm phân biệt nguồn. Việc dùng nhãn y đóng góp +1,484 [1,333, 1,640] mAP nhưng giảm 0,373 điểm phân biệt nguồn ở 25/25 lớp. CI95 ghép 25 lớp, 5.000 lượt seed 42, giữ tham chiếu cố định. Không dùng trung bình này khi suy luận.

## Ưu tiên giữa các lớp và trong từng lớp photo

[Thiết kế](role_partition-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_partition.py) · [CPU](../../../experiments/ext1_pair_replay/role_partition_report.py) · [Dữ liệu](role_partition.npz) · [Kết quả](role_partition.txt)

Tách m thành trung bình từng lớp photo b và độ lệch của từng ảnh w=m−b. Sau khi chấm R độc lập, dùng nhãn để đo hai thứ tự trừ b và w. Phần w chiếm 32,56% tổng phương sai của m trên 17.100 ảnh. Ước lượng trung bình qua hai thứ tự, bỏ w làm mAP tăng 1,349 [1,019, 1,722] điểm và tỷ lệ thắng nguồn tăng 0,551 [0,365, 0,752] điểm phần trăm. Bỏ b làm mAP tăng 0,978 [0,170, 1,790]. Vì b không đổi giữa hai ảnh cùng lớp nên thứ tự nội lớp giữ nguyên ngoài sai số số học. Chênh hai hiệu ứng mAP +0,371 [−0,574, 1,378], chưa đủ để nói phần w lớn hơn. Cả hai thao tác dùng nhãn, không dùng khi suy luận. Không coi đây là cận trên cho phương pháp zero-data.
