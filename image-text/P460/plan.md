# P460 · Kiểm tra độ khó của tên bằng biên logit

Giữ các cặp P459. Thay log hạng bằng −log xác suất DD từ P308. Hiệu hai log xác suất bằng hiệu logit trước softmax dưới cùng beta. Kiểm tra cả tỷ lệ trực tiếp và ghép đối chiếu P449, ngừng nếu chênh trên 0,01 điểm phần trăm. So đối chứng trừ trung vị ngoài hai lớp theo tiêu chí P459. Nếu không vượt, không tiếp tục giả thuyết độ khó cố định. Bổ sung chẩn đoán hiệu số giữa ghép bằng logit và ghép bằng log hạng trên cùng neo, CI 95% theo lớp, cố định đối thủ, 10.000 lượt seed 42. Chỉ hậu kiểm có nhãn, không chấm mAP, không TU.
