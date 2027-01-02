# Patch tốt có còn tốt khi đổi ảnh đích?

Chỉ chẩn đoán. Dùng [cặp cùng nguồn](PAIRED_ROUTING_RESULTS.md), mỗi nguồn một phiếu. Mọi sketch và photo nguồn truy vấn độc lập vào photo `ext_`. Tách đích thành hai nửa theo lớp, giữ các bản giống hệt theo pixel chung nửa. Seed 42, đảo chiều, AP toàn nửa và AP@200.

Dùng nhãn nửa A tìm patch đứng đầu trong 49 trên từng truy vấn. Chấm chính patch ấy trên B. Thử chuyển giữa sketch và photo nguồn bằng patch gần nhất [theo cosine](BILATERAL_PROTOCOL.md). So với tự chọn, gần FP, cùng vị trí và ghép sai nguồn cùng lớp. Báo cả trường hợp FP cách nhau ≤5 AP ở A.

Không dùng kết quả như điểm phương pháp.
