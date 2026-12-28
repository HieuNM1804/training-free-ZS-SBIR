# P241 · Khi tách sketch và photo, fixed-prefix có tác dụng khác nhau

Đã chấm đủ hai split phát triển với cùng checkpoint, 32.875 từ CLIP, Dot β=90, một sketch mỗi lượt và photo giữ trùng. Route thay truy vấn ở block cuối bằng CLS đầu vào, chỉ đọc 49 patch, giữ residual CLS và MLP. Mẫu drawing ở sketch, photo of the ở photo. Cột cuối dùng mAP@200.

| Sketch | Photo | Ext‑1 mAP@all | Ext‑2 |
|---|---|---:|---:|
| CLIP cosine trực tiếp | CLIP | 30,161 | 36,176 |
| CLIP qua từ | CLIP qua từ | 74,313 | 72,871 |
| Route | CLIP qua từ | 75,706 | 72,333 |
| CLIP qua từ | Route | 75,072 | 74,345 |
| Route | Route | 76,469 | 73,458 |
| Route bỏ cộng CLS | Route | 70,912 | 68,838 |

Lợi thế khi chỉ thay photo so với đổi cả hai phía đảo chiều −1,398 [−3,378 đến +0,510] và +0,888 [−0,993 đến +2,779]. Trong nhóm trượt tên, +0,586 và +2,941. Phân nhóm theo đầu ra Route có thể tạo thiên lệch chọn mẫu. Không dùng nó làm tiêu chí ra quyết định khi truy hồi. Bỏ residual CLS làm mất điểm trên cả hai tập ngay cả khi bỏ bốn lớp chung. Trong hợp hai top 200, trung bình mỗi truy vấn sửa 506 nhưng hỏng 2.212 cặp trên Ext‑1 và sửa 862 nhưng hỏng 2.444 trên Ext‑2. Đếm đảo dấu nghiêm ngặt. Các cặp hòa tách riêng. Đổi từ điểm evaluator sang giá trị thô chỉ để chẩn đoán thay đổi trung bình dưới 0,001 điểm ở cả hai split. Không có bằng chứng rằng hòa gây ra mức mất 4–6 điểm.

Xem scores.csv, conditional.csv và plan.md. Bootstrap 10.000 lần theo cụm lớp seed 42. Hiệu ứng trên lớp duy nhất chỉ là kiểm tra độ nhạy. Nghiên cứu tiếp bằng cách giữ riêng xác suất tự đọc CLS rồi đổi cách đọc patch ở P242. Chưa xác lập novelty.
