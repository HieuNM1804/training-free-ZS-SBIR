## P301 · sketch-word-sufficiency

Oracle chọn theo AP từng sketch, toàn bộ photo. Từ đầu 63,55 / 59,41. Tốt nhất trong 32 đạt 86,28 / 90,37. Giữ cả 1074 / 1630 sketch thiếu tên trong mẫu số. Đây là phép đo dùng đáp án.

# P301 · Lượng thông tin sẵn có trong 32 từ đầu

Chẩn đoán sau chấm. Đóng băng DD. Lấy từng tọa độ từ làm vector sketch one-hot và xếp photo theo đúng tích vô hướng. Đo AP tốt nhất có thể đạt bằng một tọa độ trong 1, 5, 32, 512 và cả từ điển. Tách nhóm có tên đúng ngoài 512, nhóm thiếu tên và tất cả. So với chỉ dùng tên đúng và với giữ DD nếu chọn từ tệ hơn. Chọn theo AP dùng nhãn và toàn bộ gallery, tuyệt đối không tính là method. Đây là giới hạn của phép đọc một từ với đúng photo DD, không là trần của tổ hợp. Nếu ở nhóm khó vẫn có từ thay thế tốt trong top 32 thì chẩn đoán theo literal hit có thể bỏ sót thông tin quan trọng. Báo cáo cả những từ đứng đầu thực sự và địa chỉ X/Y để kiểm tra lại. Không thay ảnh hay dùng TU.

