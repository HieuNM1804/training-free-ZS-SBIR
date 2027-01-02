# Thước đo có đổi kết luận về attention?

Giữ nguyên từng thứ hạng, cặp sketch và ảnh nguồn trong [chẩn đoán trước](PAIRED_ROUTING_RESULTS.md). Chấm AP@all và AP@200 trên cùng photo `ext_` ở từng split. So các cặp patch có AP phân biệt, sau đó chỉ giữ đúng những cặp phân biệt ở cả hai độ sâu và cả hai miền. Thống kê thêm tỷ lệ hòa. Tính CI ghép lớp, seed 42.

Đo riêng Query FP và Query gốc, cả 49 patch và 12 patch gần FP. Chỉ kết luận chọn patch kém riêng ở sketch nếu chênh lệch âm có cùng chiều và CI 95% dưới 0 trên hai split ở cùng mức cắt. Giữ nguyên chỉ số benchmark chính.
