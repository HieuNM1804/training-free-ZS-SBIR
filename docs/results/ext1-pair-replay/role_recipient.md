# Thành phần chung của CLS và các patch có làm lệch thứ hạng?

18/12/2026 · Ext‑1 phát triển · `research/cls-recipient-contrast` · `4922e206` · T4 · ViT-B/32 khóa. [Kế hoạch](role_recipient-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_recipient.py) · [CPU](../../../experiments/ext1_pair_replay/role_recipient_report.py) · [Dữ liệu](role_recipient.npz) · [Bảng](role_recipient.txt).

Với mỗi lần ghi ở block cuối, gọi B là trung bình đầu ra trên 49 patch, S là đầu ra của CLS trừ B. Dùng cùng đầu ra gốc ở mọi đường khác, kể cả MLP khi kiểm tra attention. Dùng LN, phép chiếu và cosine gốc. Đây là phân rã tác dụng trực tiếp. MLP tác động riêng từng token. Không diễn giải B là đường truyền liên token.

| Phép tách | Gốc | Bỏ B | Bỏ S | Bỏ cả hai | Tác dụng B | Tác dụng S |
|---|---:|---:|---:|---:|---:|---:|
| Attention |30,161|10,447|26,659|12,137|+17,118|+0,906|
| MLP |30,161|27,904|34,947|36,396|+0,404|−6,639|

Đơn vị là điểm mAP, 14.179 sketch và đủ 17.100 photo. Hai cột cuối bình quân hai thứ tự thêm thành phần. CI95 lấy mẫu ghép theo 25 lớp truy vấn, 5.000 lần, seed 42. Tác dụng S ở MLP là −6,639 [−8,609, −4,755], âm trên 24 lớp. Mức thắng ảnh nguồn trước 99 ảnh nguồn còn lại cùng lớp cũng giảm 0,728 điểm phần trăm [−1,033, −0,417]. Tác dụng B ở MLP có CI [−0,712, 1,519]. Bỏ B attention giảm trên cả 25 lớp.

Cosine chiếu tuyến tính của đầu ra CLS với trung bình patch cùng ảnh trừ khác ảnh ở block 12 bằng 0,163 và 0,212 với attention, 0,003 và 0,009 với MLP, lần lượt trên sketch và photo. Đây là trung bình trên tất cả cặp khác ảnh, gồm cả cặp cùng lớp. Đối chứng không chứng minh nguồn gốc tín hiệu là texture hay shape.

**Bác bỏ phép trừ phần chung.** Mức suy giảm của CLS sau MLP cần được kiểm tra lại khi cố định cùng trạng thái và thay đổi cách đo. Chiếu tuyến tính ở các tầng trước chỉ để chẩn đoán, không dùng chọn tầng.
