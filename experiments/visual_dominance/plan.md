# P142 · Chi phí nếu phải giữ các cặp đang đúng

Khóa 2026-12-25T08:06:08.6243830+07:00. Cùng mẫu 153600 cặp P141. Với p đúng ở i, n đúng ở j, chỉ cần s_i(p) ≤ s_j(p) và s_i(n) ≥ s_j(n) là hai so sánh đúng nghiêm ngặt không cùng khả thi với mọi hàm tăng theo từng photo. Tính ghép dung lượng cực đại trên đồ thị trội hai chiều, mọi sketch hai lớp. Đối chiếu với cận chỉ dùng lỗi P141. Dùng trọng số hạng cố định chỉ để phân rã và trọng số đều làm chính, bootstrap 10000 lấy lại hai đầu lớp seed 42. Đối chiếu thuật toán bằng phủ đỉnh vét cạn, kiểm tra mọi cận trên toàn cặp không thấp hơn P141 và không lớn hơn khối lượng lỗi kể cả hòa. Mọi tính toán sau chấm. Không sửa điểm.

H1 tăng CLIP→FP của P141 đảo dấu khi giữ cả cặp đang đúng theo trọng số đều. H2 hiệu NP→FP và Qfix−Pfix vẫn dương ở trọng số đều. Đòi CI95, hai nửa và bỏ từng lớp cùng dấu. Nếu H1 đúng, bác suy diễn FP làm mất khả năng phân biệt tổng thể. Không coi các cận này là dự đoán mAP.
