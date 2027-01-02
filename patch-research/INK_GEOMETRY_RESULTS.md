# Độ nhạy có phụ thuộc hướng biến đổi, nhưng chi phí cao và mức tăng thấp

[Giao thức d8123539](INK_GEOMETRY_PROTOCOL.md) · [Mã 454affb7](patchstudy/ink_geometry.py) · [Ext-1](patchstudy/ink_geometry_1.json) · [Ext-2](patchstudy/ink_geometry_2.json)

**Dừng hướng xóa từng ô mực.** Dùng đúng hướng khi xóa hơn trung bình chỉ số của ba phép xoay 0,99 [0,67, 1,30] / 0,97 [0,28, 1,88] điểm mAP. Điều này chỉ ra độ lớn thay đổi hình học đơn thuần chưa tái hiện được hiệu ứng. Tuy nhiên, so với [hai bản đơn giản](SKETCH_CLOSURE_RESULTS.md), phương pháp vẫn kém 0,35 / 2,18 điểm và cần hơn 16 lượt đọc bổ sung mỗi hình.

| Cấu hình | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|Hướng xóa thật|77,511 / 82,987 / 6,883 / 74,119|75,915 / 73,969 / 5,073 / 37,679|
|Xoay quanh Q, seed 42|76,412 / 82,259 / 6,982 / 74,244|74,975 / 73,000 / 5,633 / 39,959|
|Xoay quanh Q, seed 43|76,607 / 82,403 / 6,961 / 75,398|74,835 / 72,872 / 5,767 / 39,958|
|Xoay quanh Q, seed 44|76,538 / 82,379 / 6,919 / 74,547|75,029 / 73,090 / 5,514 / 39,247|
|Đảo dấu phần vuông góc|77,108 / 83,194 / 6,651 / 73,905|75,779 / 73,690 / 5,247 / 38,236|
|Tuyến tính hóa|77,468 / 83,168 / 6,813 / 74,083|75,983 / 73,997 / 5,128 / 37,940|
|Căn kỳ vọng phương sai sau xoay|76,726 / 82,633 / 6,905 / 75,391|75,354 / 73,333 / 5,601 / 39,453|
|Khoảng cách đến trung bình theo q|76,710 / 82,672 / 6,912 / 75,412|75,352 / 73,316 / 5,640 / 39,594|
|Khoảng cách đến tâm từ vựng|76,755 / 82,574 / 6,947 / 75,782|75,295 / 73,309 / 5,577 / 39,595|
|Độ nhạy qua phép chiếu CLIP|76,723 / 82,537 / 6,954 / 76,015|75,303 / 73,300 / 5,601 / 39,351|
|P376 hai bản|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|

- Ba phép xoay giữ tích vô hướng với Q và mọi cặp vector xóa trong cùng sketch. Xoay trừ P376 +0,08 [−0,16, 0,34] / −0,38 [−1,26, 0,26]. Tỷ lệ đổi từ đầu với hướng thật 21,66% / 21,81%, khi xoay khoảng 24,1–24,3% / 25,3–25,4%. Chỉ đổi nhiều từ chưa đảm bảo tăng AP.
- Tuyến tính hóa trừ đẳng hướng +0,74 [0,42, 1,06] / +0,63 [−0,02, 1,38]. Dự đoán thứ hai chưa được xác nhận ở cả hai split. Dù đảo dấu phần vuông góc vẫn giữ được một phần tăng, không thể kết luận đã định vị được đối tượng. Trắng là tỷ lệ truy vấn không có ảnh đúng trong top 200.
- So với báo cáo [độ lệch chuẩn log xác suất](INK_CONTRAST_RESULTS.md), phát lại chênh đúng 0 mAP cả hai split. Sai số tối đa khi kiểm tra ma trận Gram trên 126 sketch đầu mỗi tập dưới 7,67 × 10⁻¹⁵. Thay lô truy vấn và dựng lại chỉ mục từ vector sau khi thay gallery cho sai số tổng bốn điểm dưới 4,47 × 10⁻¹⁵. Kiểm tra từ pixel đã thực hiện cho hướng thật ở lượt trước. Tám cấu hình đối chiếu KD-SBIR lệch dưới 0,000022 điểm mỗi truy vấn. A100 40 GB, 8 worker chấm. Bootstrap lớp ghép 10.000 lần, seed 42. Chưa hiệu chỉnh nhiều phép thử. Không dùng TU-Berlin.
- Khôi phục được chính phiên Colab trước đó. Log gốc kết thúc DONE. SHA-256 hai JSON trước khi định dạng lại trên Git là 6bc245e72a480b7928acd8546819b6cdbccb1ae3179d3beb40ce14ad349adde0 và 2f1b0f5cd9a23e34d50e44e6f4de5affcb6ac42fd45d8026a97cf51bb7653869. Chỉ dùng kết quả A100 qua training-free.ipynb. Lượt nạp dự phòng trên Windows không đóng góp vào điểm.
