# Kiểm soát sau chấm. Giữ cùng tử số và đổi chuẩn hóa photo

Với W₀ và Z, ký hiệu p,q cho sketch và photo, r là trọng số văn bản. Đo A=p·q, C=(pr)·(qr)/[(p·r)(q·r)], M=(pr²)·q/(p·r), H=A/(q·r). C và M có cùng tử số theo từng cặp, H và A có cùng tử số gốc. Thực hiện cả bốn thứ tự trực tiếp bằng stable sort float64 trên tích của phân bố gốc FP32, không lấy điểm kiểm tra này làm mAP chính thức. H0 là hiệu đổi tử và hiệu đổi mẫu có dấu giống nhau hoặc nhỏ hơn 1,5. Phân bổ tương tác đối xứng, CI95 ghép lớp. T4 0 W₀ đối chứng cùng từ điển B1, T4 1 Z. Không áp dụng cho B1 vì không chuẩn hóa photo theo tên.

