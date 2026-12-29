# P643–646 · Phân biệt mất thông tin và cách dùng thông tin

Gọi T là ma trận 32.875 × 512 của các vector từ được CLIP chuẩn hóa, C là T sau khi trừ trung bình hàng. Với x là vector đơn vị DD trước khi đọc qua từ điển, p = softmax(90 Tx), ta có

    log p − mean(log p) = 90 Cx
    x = (CᵀC)⁻¹ Cᵀ (log p − mean(log p)) / 90

Đẳng thức dưới cần C đủ hạng cột, p dương và chính xác số học. Dùng [biến đổi log tỉ số tâm của Aitchison](https://doi.org/10.1111/j.2517-6161.1982.tb01195.x) và phép nghịch đảo trái chuẩn. Chẩn đoán áp dụng cho phân bố đầy đủ. Cắt top k làm thay đổi lập luận.

[P643](results643.csv) cho thấy số điều kiện của C khoảng 74.783, không có xác suất 0 trên mẫu. Khôi phục từ float32 **không đạt** ngưỡng sai số L2 tối đa 10⁻⁴. Hơn 99,7% năng lượng sai số nằm trên hướng suy biến yếu nhất. Float64 làm giảm sai số tối đa xuống dưới 6,7×10⁻⁷. [P645–646](results645.csv) đo cosine trên biểu diễn DD trước softmax và trên vector tái tạo. Độ lệch mAP 0,00003 / −0,00022 ở float32. P645 lỗi trùng biến khi ghi. P645v dùng lô 512, sai số khác ở 8 photo cuối Ext‑2. P646 trở về cùng lô 256 với P643, tái lập sai số trong 3×10⁻¹⁹.

[P644](results644.csv) chỉ xét bộ bốn gồm hai truy vấn xếp sai ngược chiều. Tích vô hướng log p đã trừ trung bình cho tỷ lệ ghép đúng 34,90% / 39,35%. Dưới mốc 50% đặt trước. Phép chọn theo lỗi DD khiến chỉ số này không đại diện toàn tập. Không có bằng chứng ủng hộ thay bằng khoảng cách tuyến tính này. Chạy report644.py và report646.py từ NPZ. Hai mẫu và gallery giữ nguyên như [P630](../P630/README.md).

## P647–648 · Từ đóng góp lớn nhất

[P647](results647.csv) ghép theo điểm DD, so khoảng cách tới từ đầu ở từng phía. Chỉ dùng d647v do đồng điểm khi xếp 200 hạng và chuẩn hóa thiệt hại theo từng truy vấn. [P648](results648.csv) kiểm soát thêm xác suất từ đầu và tổng bình phương xác suất. Chỉ bao phủ 0,195% trọng số mất AP đo được trên Ext‑2 ở dung sai 5%. Loại giả thuyết. Dùng coverage648.py để đánh dấu các ô thiếu bằng chứng.

## P649–653 · Độ sâu và lựa chọn cách đọc

[Bảy cấu hình](results651.csv) trên 1.000 / 840 truy vấn giữ đủ gallery. 0 là DD, 1 là query tự nhiên 49 patch, 3 là thông điệp FP trước residual và MLP. Cùng từ điển và beta 90. [Trần có nhãn](upper651.csv) 83,197 / 81,703 khi chọn cấu hình theo AP của từng sketch. Nếu chỉ đổi ở các sketch không có ảnh đúng trong top 200 thì tăng tối đa 0,535 / 0,547. Không áp dụng ở truy hồi. [P652](results652.csv) và [P653](results653.csv) tái lập AP từng sketch. Ở Ext‑1, thay riêng photo bằng FP tăng 2,165 điểm và phần của ảnh đúng cùng nằm sau hạng 200 tăng 2,212. Ở Ext‑2 phần đó chỉ tăng 0,262, CI chứa 0. [Đồng điểm](ties651.csv) đã kiểm tra cả hai cách cắt.

## P654–657 · Phản chứng

[P654](results654.csv) hoán đổi độ lớn và hướng làm mất chuẩn tổng bằng một. [P655](results655.csv) giữ phân bố hợp lệ bằng khớp chuẩn, tăng 1,104 / giảm 2,209. Loại. [P656](results656.csv) có nhãn, đổi phía sketch không dự báo ổn định tác động ở photo. [P657](results657.csv) tại thứ tự ảnh đúng thứ l, đóng góp của mỗi lớp sai bằng chênh số ảnh sai đi trước nhân l/(r_D r_F), chia cho số ảnh đúng lớn hơn trong hai danh sách. Phần thứ tự chung của AP@200 giảm 0,827 / 1,400 điểm. Phần còn lại gồm thay đổi số ảnh đúng và mẫu số. Đây là phân rã sau chấm.

## Tái lập

Từ thư mục này, chạy các script trong [replay.txt](replay.txt) với Python và NumPy. Dữ liệu đối chiếu phụ thuộc các NPZ trong P630. Các script GPU chạy trong môi trường của P630. P655v khớp chuẩn sai lệch tối đa 1,79×10⁻⁷. Tất cả là pilot phát triển. Không có ứng viên qua ngưỡng chấm toàn tập. CI 95% từng phép đo dùng 10.000 lượt bootstrap theo lớp truy vấn với seed 42, chưa hiệu chỉnh nhiều so sánh.
