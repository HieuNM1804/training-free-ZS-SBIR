# P614 · Quan hệ giữa các vùng sau khi giữ đóng góp của từng head

Trên 83 lớp tham chiếu, buộc bằng chứng đến từ hai vùng khác nhau không cải thiện khả năng nhận ra photo khác nguồn cùng lớp. Với 15 ảnh sai cố định, FP thắng 92,646% cặp. A đạt 92,094%, chênh −0,552 [−0,799, −0,341] điểm phần trăm. B đạt 92,297%, chênh −0,349 [−0,518, −0,205]. FP tái lập P586 với sai lệch bằng 0. Cả hai bị loại trước vòng chấm gallery. Đây là tỷ lệ thắng cặp trên tập tham chiếu.

Phép trừ này giữ phần tích chéo của các đóng góp patch sau khi đã định tuyến theo head. Nó không giữ định danh bộ phận và không bảo đảm hai vùng thuộc các bộ phận khác nhau. P614 chưa kiểm tra mô hình chọn chi tiết có điều kiện theo đối tượng. [Kế hoạch](plan.md) · [Mã](ab614.py) · [Kết quả](effects.csv) · [Theo lớp](classes.csv). Tái lập qua report.py đối chiếu P575/d586.
