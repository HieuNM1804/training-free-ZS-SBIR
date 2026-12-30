# P899–900 · Một photo có tự báo được lỗi không?

[Thiết kế](plan.md) · [Đối chứng khác lớp](plan900.md) · [Bảng](effects.csv). Mẫu P871, photo F49, 32.875 token, β=90, đủ gallery. Từng AP trùng P897. Bootstrap 10.000 lượt seed 42. Nhóm theo lớp photo ở P899 và lớp truy vấn ở P900, điều kiện theo bộ đối diện cố định.

Với F là phân bố F49 của photo, h = log(F·N50) − log(F·N49) từ chính ảnh đó. Trong mỗi lớp photo, nửa có h cao hơn trung vị có xác suất xuất hiện sai dưới DD **thấp hơn** 0,149 / 0,205 điểm phần trăm. Tỷ lệ xuất hiện đúng với P376 cũng thấp hơn 21,39 / 14,62 điểm. Chuẩn L2 cao có cả tỷ lệ sai và đúng cao hơn. Bác bỏ việc dùng h để phạt ảnh.

Ở P900, lấy độ phổ biến trong các truy vấn DD sai lớp ở nửa lớp chẵn lẻ đối diện, trừ trung bình theo lớp photo. Tổng trên các ảnh DD sai trong top 200 có kỳ vọng +0,147 / +0,366. Tổng trên ảnh đúng N49 là +0,366 / +0,389. Hai phép cộng có số phần tử khác nhau. Thống kê sau chấm, chưa có can thiệp nhân quả. Xem list 0 cho top 200 thật, list 1 cho 200 ảnh sai đầu tiên.
