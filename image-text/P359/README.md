# P359 · Phân biệt hai lớp và xếp hạng ảnh riêng lẻ

Khi chọn hai từ đối lập từ nhãn photo của nửa gallery và loại hai tên lớp, DD phân biệt cặp sketch với AUC 99,545 / 99,271. Cả hai dấu của từng cặp từ đều tái lập ở nửa gallery khác. Không chọn cặp theo lỗi. Thử nghiệm chỉ có ý nghĩa có điều kiện khi biết cặp lớp. Không dùng từ được chọn để truy hồi. Một dịch chuyển hằng theo từ có thể làm sai quyết định cho từng ảnh mà AUC hoàn toàn không đổi.

Ngắt từng phép cộng rồi lấy trung bình 11 thay đổi theo phương tiếp tuyến cho mỗi loại. Thay đổi attention cho AUC +0,027 / +0,054 với cả hai CI qua 0, mAP −3,597 / −2,519. MLP cho AUC −0,059 / −0,101 và mAP −5,475 / −4,148. Không lần nào trong hai phép đưa được tên thật từ ngoài 512 vào top 32. Loại. Kết quả tính trên pilot 40 sketch/lớp, tất cả photo. Chạy launch.py, fetch.py, report.py trong môi trường P353. Bootstrap AUC theo lớp, đếm cạnh bằng tích số lần rút hai đầu. Bảng scores.csv tách riêng điểm mAP và auc.csv chứa phép chẩn đoán.
