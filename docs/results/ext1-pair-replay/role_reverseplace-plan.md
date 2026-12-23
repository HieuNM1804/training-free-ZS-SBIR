# Chiều đánh giá và độ nhạy ở block cuối

22/12/2026 · `research/native-head-location-independence`, 4922e206. Chẩn đoán nối tiếp [C và U](role_nativeplace.md), cùng dữ liệu Ext‑1, GPU, seed, phân tách hai từ điển và mọi cấu hình. Tính cả hai chiều trên đúng một ma trận điểm mỗi lần, giữ 14.179 sketch và 17.100 photo. Không đổi vai trò encoder, template hay chuẩn hóa. Không dùng điểm ngược để truy hồi.

Với từng chiều, tính D=(C−U) trên sketch trừ (C−U) trên photo. Cân đều 25 lớp để giữ trọng số lớp qua đảo chiều. D thuận và D ngược đều dương theo CI95 ghép cụm 5.000 lần ở @all và @200 mới kết luận độ nhạy cao hơn theo miền sketch trong cả hai chiều. Nếu đổi dấu ổn định thì nhạy theo vai trò. Kiểm tra nửa tổng và nửa hiệu. Không suy ra hai nhóm độc lập hay loại bỏ nhiễu do số ảnh, vai trò encoder hoặc nguồn gốc sketch. Tái lập chiều thuận. Đây là chẩn đoán, không phải MVP.
