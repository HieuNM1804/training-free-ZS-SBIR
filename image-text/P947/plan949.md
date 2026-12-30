# P949. Cặp từ tái xuất hiện tự nhiên

Hậu kiểm kết quả P948, không dùng sketch khác trong suy luận. Chuẩn hoá thứ tự ID của hai từ. Với các cặp sát điểm P947, đo tỷ trọng |ΔAP| có cùng cặp ở sketch khác cùng lớp khác ảnh nguồn và ở lớp khác. Nếu tỷ trọng dưới 25% trên một tập thì không suy rộng phép so sánh đó. Nếu đủ, đối chiếu dấu hiệu ứng nửa đối diện của chính sketch và của sketch khác, tính theo |ΔAP|. CI bootstrap cụm lớp 10.000 lần seed 42. Không dùng phép thử để chọn từ khi truy vấn.
