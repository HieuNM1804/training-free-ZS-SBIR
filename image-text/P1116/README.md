# P1116 | Các tầng trước khi đọc đặc trưng cuối còn phân biệt được lớp đúng không?

Trên 78 / 61 ca sai ở cả bốn cách đọc P1115, AUC tốt nhất trong 26 phép đọc tín hiệu trung gian P1095 đạt 55,01 ở patch09 Ext‑1 và 53,49 ở patch10 Ext‑2. Không đạt tiêu chí đã đặt trước trên cả hai tập.

Với mỗi sketch, so photo cùng lớp và photo thuộc lớp sai đứng đầu theo N49 trong các tên ánh xạ được, loại chính nguồn khỏi phép chẩn đoán. Trung bình AUC hai phần dữ liệu P1095. Nhóm đã chọn theo lỗi đầu ra nên không diễn giải so sánh với đầu ra như tác động nhân quả. AUC trên nhóm này không phải mAP. Không thay đổi xếp hạng.

Chạy audit.py với P1111, P1028, P1108 và P1095. Dùng bootstrap 10.000 lượt theo lớp, seed 42, hiệu chỉnh đồng thời 26 phép đọc và ba đối chiếu trong từng split. Hai tập dùng đuôi 0,025 mỗi tập. Cận dưới tốt nhất chưa vượt ngẫu nhiên một cách thuyết phục. Không kết luận tín hiệu cấu trúc đã mất.
