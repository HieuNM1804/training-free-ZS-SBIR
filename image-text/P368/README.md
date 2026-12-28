# P368 · Bảo toàn quan hệ vị trí tương đối trong attention

Loại. Trên pilot 1.000 / 840 sketch và gallery đầy đủ, thay thành phần tường minh theo độ lệch đạt 76,108 / 74,209, chênh −0,315 [−0,741, +0,098] / −0,299 [−0,834, +0,272] so với DD. Ròng +2 / −4 lượt trúng, không hồi phục từ ngoài hạng 512. Xóa thành phần đó gây −2,511 / −2,485. Tráo hiệu chỉnh cho −0,210 / −0,550. Chỉ can thiệp block đầu cho −0,124 / −0,200.

Nửa lệch tâm nhiều hơn chênh −0,260 [−0,770, +0,270] / +0,392 [−0,575, +1,334] điểm so với nửa ít lệch về tác động của phép thay. Baseline cũng không cho chênh lệch rõ. Không thấy hiệu ứng dự đoán. Không suy rộng kết luận này sang các đường truyền gián tiếp của vị trí. Thước đo trọng tâm là đại lượng thay thế dựa trên đầu ra conv1, chưa phải vị trí thật của vật thể.

Trong môi trường P351 chạy start368.py offset368a rồi measure.py. Mã trích xuất chỉ dùng một sketch trong mỗi lần gọi, 5 hàng là 5 đối chứng từ cùng tensor RGB. Không kết hợp các đầu ra. DD dùng cache khớp từng AP với P350. DD chạy lại chung với can thiệp lệch tối đa 7,16e−7 theo tọa độ vector. Giữ cả các bản trùng, toàn bộ photo DD, beta 90, 32.875 từ. Seed 42, 10.000 mẫu bootstrap theo cụm lớp ghép cặp.
