# P360 · Quyết định trước tất cả đối thủ

Trên mẫu P350, bỏ hai tên thật trong từng cặp từ do nhãn photo chọn, DD thắng 94,99% / 95,20% cặp song chỉ 78,15% / 71,79% truy vấn thắng tất cả lớp khác. Các lượt thắng mọi đối thủ vẫn đóng góp 8,75 / 7,15 điểm vào 100 trừ mAP, tức 37,09% / 28,04% phần thiếu. Trung điểm từ photo làm tỷ lệ thắng tất cả thay đổi +1,15 [−2,55, 6,30] / −5,89 [−11,97, 0,36] điểm phần trăm. Chưa chứng minh thiên lệch chung hai miền. Đối chứng trung điểm 39 sketch mỗi lớp tăng 2,85 / 5,60 điểm nhưng cả hai CI chứa 0. Mỗi lượt loại cùng chỉ số trong từng lớp khi tính trung điểm.

Hậu kiểm có nhãn với 40 sketch mỗi lớp, trung bình hai chiều chia gallery của P353, có thể chứa bản trùng giữa hai nửa. AUC mỗi cạnh khớp P359 trong 6e-8. CI theo lớp sketch có điều kiện trên tập đối thủ. Không dùng các từ hay trung điểm theo lớp trong truy hồi. Theo P359, chạy launch.py, fetch.py rồi report.py.
