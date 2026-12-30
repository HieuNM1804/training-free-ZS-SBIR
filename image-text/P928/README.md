# P928–929 · Chọn cặp làm đổi dấu kết luận

Đổi hướng N50 sang N49. Gán trọng số 1/(số hit × hạng photo đúng) cho cặp đảo hạng nghiêm ngặt. Biến động biên log đúng trừ sai trên cặp lỗi DD là −0,0322 / −0,0283. Khi chọn lỗi bằng F49 cosine ảnh là +0,1104 / +0,0665. [P928](effects928.csv).

P929 so mọi hit với mọi ảnh sai, kể cả khi thứ tự đã đúng. Trung bình đều trên toàn gallery là +0,7279 / +0,6434. Trong top 200 DD là −0,0127 / −0,0289, cả hai CI chứa 0. Phần tuyến tính +0,0421 / +0,0388 và phần dư −0,0548 / −0,0677. Top 200 chỉ có cả hai nhóm ở 38,2% / 68,9% truy vấn, gán 0 cho còn lại. [P929](effects929.csv). Điểm log chẩn đoán, không phải thay đổi mAP. Việc lấy cùng lớp khác sketch chỉ hậu kiểm.

Mẫu phát triển 1.000/840, F49 photo, β90, drawing, 32.875 từ, bootstrap 10.000 seed 42. [Kế hoạch](plan.md).
