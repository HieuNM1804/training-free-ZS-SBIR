# P558 · Hai từ khác nhau có khớp tốt hơn một từ?

Loại theo ngưỡng đã khóa. Mẫu P350 gồm 1.000 / 840 sketch và đủ 17.100 / 12.552 photo DD. Mỗi phía rút hai từ độc lập có điều kiện hai từ khác nhau. Điểm là căn xác suất khớp đúng thứ tự. Gọi D = qᵀp và C = ∑ qᵢ²pᵢ², điểm là √[(D²−C)/((1−‖q‖²)(1−‖p‖²))]. Không tham số mới. Từ khác nhau có thể diễn đạt cùng một ý.

| Cách chấm | Ext‑1 @all | Ext‑2 @200 |
|---|---:|---:|
| DD |76,423|74,508|
| Hai từ |76,111|73,600|
| Bỏ điều kiện ở mẫu số |76,115|73,299|
| Chỉ dùng phân bố biên |76,323|74,278|

Chênh lệch so với DD −0,312 [−0,710, +0,054] / −0,908 [−2,263, +0,378]. Bootstrap theo lớp 10.000 mẫu, seed 42. Top 1 ảnh sửa 7 / 22, hỏng 30 / 37. Nhóm DD đúng ảnh đầu đóng góp −0,235 / −0,834 điểm toàn mẫu. Cả hai CI chứa 0. Không suy ra nhiều từ luôn bất lợi.

Tạo cache P308 rồi chạy run.py launch, run.py check, report.py, strata.py. Mốc DD sát P350 trong 0,00014 điểm sai số tuyệt đối trung bình. Đối chiếu KD và chấm tách một tập photo ở truy vấn đầu và cuối mỗi split, sai số thô tối đa 1,79e−7. Trước khi chấm chỉ sửa đường dẫn import evaluator. Dữ liệu theo từng truy vấn ở terms*.npz.
