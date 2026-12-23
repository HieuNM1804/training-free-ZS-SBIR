# Kiểm tra đuôi sau khi xem hai nửa tách rời

Liệu trung bình cosine trên mọi ảnh sai có che lấp nhóm đối thủ khó? Dùng 100 ảnh sai cao nhất theo ranking gốc của từng nửa đối thủ. Chọn 100 theo mốc P@100 đã có. Giữ cùng cách chia, không quét số lượng. Đo cả số đảo hạng thô và AP loss khi chỉ đếm các cặp trong mỗi nửa, dùng đúng thứ tự gốc. Ảnh nguồn chỉ được loại khỏi thống kê đối chứng, không thay đổi xếp hạng gốc. Không đổi điểm hoặc tạo vector truy hồi mới.
