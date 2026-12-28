> 24/12/2026 · Chỉ chẩn đoán. Loại mọi cách suy luận dùng ảnh xám, đổi sắc, loại hướng nền và tổ hợp các biến đổi này khỏi ứng viên, bất kể điểm. Không dùng để chuyển giao.

# P90 · Màu ảnh có làm CLIP ưu tiên nhầm ảnh khi sketch thiếu màu?

[P86](P86-loi-chung.md) đo trên Ext‑1, 14.179 sketch × 17.100 ảnh. Sau hạng 200 của Z, cặp mà CLIP trực tiếp và Z cùng đặt ảnh sai lên trên nghiêm ngặt chiếm 14,7412/23,9916 điểm AP mất (61,44%, CI95 55,67–66,98%). Riêng sau 1.000 là 11,2887 điểm. 9,1928 điểm sau 200 thuộc cặp CLIP đúng Z sai phải xét riêng. [Theo lớp](../.method-worktrees/shared-prompt-error/docs/results/one-sketch/class86.csv), tỷ lệ chung của airplane là 88,66%, bell 47,11%. Chưa có bằng chứng quy nguyên nhân cho màu hay ước lượng AP thu hồi được.

[P88](P88-status.md) ghi audit exit 1, exact_rank_metrics=false. [P89](P89-independent-review.md) có thiết kế nền đổi ID trong từng lớp sai nhưng thư mục p89 chỉ có mã và launch.json khi kiểm tra. Chưa dùng hai lượt này làm kết quả. P86 có sai khác khi đảo gallery. Ba hậu tố P86 đều giảm mAP. Giữ Z 32.875 token và nguyên văn mọi câu.

**Phép thử trước khi sửa.** Giữ q và ảnh gốc. Với mỗi ảnh đúng p hạng Z >200, lấy ảnh sai n có điểm Z cao hơn gần nhất, bỏ mức có nhiều ID. Lấy đối chứng phía dưới tương tự. Tách bốn dấu CLIP × Z, hòa riêng. Với cùng bộ ba, khử sắc từng ảnh p, n rồi cả hai bằng cách lặp kênh Y=0,299R+0,587G+0,114B. Đo thay đổi biên p trừ n ở cả hai bảng. Dự đoán n mất lợi thế khi bỏ màu, mạnh hơn ở nhóm cùng sai so với chỉ Z sai sau ghép theo dải hạng và độ lớn biên Z. Đảo kênh sắc giữ Y và biên độ sắc trong miền hợp lệ để kiểm tra tác dụng riêng của sắc so với mất thông tin.

**Vai trò text nếu qua phép thử.** Tại từng photo, tính hai phân bố Z gốc a và xám b. Chỉ lấy phần bằng chứng từ còn chung ở cả hai ảnh, c_i=min(a_i,b_i), giữ nguyên tổng chưa chuẩn hóa. Chấm q_Z·c. Đối chứng bằng ảnh xám, trung bình hai bảng, và a nhân tổng c để tách phạt ảnh nhạy màu khỏi chọn đúng token. Khác dịch ghép P88, ở đây q cố định. Kiểm tra thêm chuẩn hóa c để đo ảnh hưởng của tổng khối lượng.

Bác giả thuyết nếu cận dưới CI95 của lợi thế biên CLIP hoặc Z không dương, hay phạt toàn ảnh giải thích hết lợi ích. Bootstrap ghép lớp 10.000 lần seed 42. Báo cặp sửa/hỏng, vào/ra 200, AP từng lớp, mAP@all toàn bảng so Z 75,101004, ngưỡng 76,601004. Chưa chạy P90 hay xác nhận tính mới.
