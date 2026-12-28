# P367 · Đọc tiền tố cố định trong CLIP text

Loại. Mẫu 1.000 và 840 sketch với toàn gallery. Thay phân phối p trong tiền tố đạt 76,164 / 74,758. So với DD cùng mẫu là −0,259 [−0,551, +0,014] / +0,250 [−0,033, +0,558]. Chỉ số trúng ròng top 32 là 0 / +6, không kéo được tên nào từ ngoài hạng 512. Tráo p cho 76,187 / 74,579. Không có căn cứ để chọn cách can thiệp này.

Chỉ thay tổng attention m đạt 74,185 / 74,014, thay đổi −2,238 [−4,148, −0,559] / −0,495 [−4,626, +2,443]. Thêm ròng 34 / 48 lượt trúng. 41 / 53 ca thêm tên tăng trung bình 5,623 / 2,715 AP, đóng góp +0,231 / +0,171 mAP toàn mẫu. Trên Ext-1, 645 ca vẫn trúng tên đóng góp −2,032. Trên Ext-2, 120 ca thiếu tên đóng góp −1,002 nhưng CI [−4,630, +1,372] rộng. Xem groups.csv. Phân nhóm sau can thiệp, không gán nhân quả cho hit.

Chạy launch.py, fetch.py, report.py và groups.py với cache P350/351/308 và cầu nối như P365. Cột DD tái lập chính xác từng AP. Base và same chạy lại text với sai lệch tuyệt đối lớn nhất dưới 1e−6 so với bank DD. Thứ tự thô trong npz là DD, base, p, m, both, shuffle, same. Sai số làm tròn của điểm đối chứng nằm dưới 0,0001 mAP. Lần chạy đầu dừng trước chấm vì hai tensor thiếu chiều batch ở both. Đã sửa và chạy lại đầy đủ.
