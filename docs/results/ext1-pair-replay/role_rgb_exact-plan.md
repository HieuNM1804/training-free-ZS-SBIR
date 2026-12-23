# Xác định phép tính làm sai khác khi tái lập đầu vào

18/12/2026 · Ext‑1 · T4 · e04f01ef · research/patch-tangent-readout. Lần kiểm tra đầu đạt cùng byte và cùng tensor khi chuẩn hóa trên CPU, vượt 1e−5 ở CLS photo. Tách đúng CPU và GPU từ cùng tensor pixel nguyên, dùng cùng backbone, kích thước batch và thứ tự. Kiểm tra tensor nguyên có thể tái dựng chính xác từ tensor RGB đã chuẩn hóa của ảnh gốc. Giữ nguyên ngưỡng 1e−5 cho đường tham chiếu, báo cả đường CPU và số ảnh vượt ngưỡng. Hai lần forward chỉ dùng kiểm thử độc lập, không lấy trung bình hoặc kết hợp kết quả.
