# P08 — Kết quả trên Sketchy Ext-1

Kaggle offline, CLIP ViT-B/32, 1.000 sketch (40/lớp), 17.100 photo. Chỉ một sketch mỗi lần. 49 cấu hình A-B-A khớp điểm và hạng, đầu vào hai ảnh bị từ chối. Lượt go08 lỗi dấu câu khi tách token, chưa có điểm. go08b mã hóa nguyên câu, xác minh đủ 1.202 hàng gốc. Không dùng TU.

Cặp chung thắng cả ba là short:plain. B1 68,56 → 70,20; z 77,15 → 77,68; Z 74,64 → 75,29. Shape:shape đổi +0,04 / −1,29 / −1,90 điểm, số đúng top 200 đổi +0,82 / −2,42 / −4,18. Bác bỏ lợi thế chung của chi tiết hình học so với câu trung tính. Không suy ra nguyên nhân của hiệu ứng ngữ cảnh.

Chọn riêng theo nhãn lớp ở 20 mẫu đầu rồi đo ở 20 mẫu sau: B1 +3,92 [2,23;5,90], z +2,91 [1,53;4,40], Z +4,03 [2,53;5,70]. CI 95% bootstrap theo lớp. Chỉ 13, 11, 10 lớp giữ nguyên cặp dẫn đầu. Bảng theo lớp là phân tích cần nhãn, không phải phương pháp SBIR. Không chốt cấu hình chuyển giao từ pilot này. Xem [bảng lớp](sq_go08b/best.md) và [chi tiết](sq_go08b/class_winners.csv).
