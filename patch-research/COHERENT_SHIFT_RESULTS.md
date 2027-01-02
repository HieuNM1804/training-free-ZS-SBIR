# Đối chứng cùng dịch chuyển thắng phần dư chọn theo pha

[Thiết kế d7b339f2](COHERENT_SHIFT_PROTOCOL.md) · [Mã hóa 29ea47e9](patchstudy/coherent_encode.py) · [Đánh giá c5074187](patchstudy/coherent_grade.py) · Mã hóa [1](patchstudy/coherent_encode_1.json), [2](patchstudy/coherent_encode_2.json) · Kết quả [1](patchstudy/coherent_grade_1.json), [2](patchstudy/coherent_grade_2.json)

**Dừng lọc tên bằng lệch pha.** So với chỉ dịch C, phép lọc chênh −0,31 [−0,89, 0,18] / −0,23 [−0,68, 0,32] điểm mAP. So với P376 +0,20 [−0,48, 0,77] / −0,12 [−0,76, 0,55]. So với hai bản −1,22 [−2,55, −0,02] / −2,90 [−4,45, −1,42]. Cả hai điểm vẫn hơn FP, +7,48 [4,90, 10,17] / +10,51 [6,56, 14,69], nhưng chưa cho thấy phần mới đóng góp vào mức tăng đó.

## Phép thử

C dịch tuần hoàn 16 pixel trái, phải, lên, xuống. D đảo dấu hướng dịch tùy tần số, cùng dấu cho ba kênh và cặp tần số liên hợp. D′ dùng trường dấu độc lập. Mỗi điều kiện lấy trung bình bốn logit rồi softmax theo từ. Hai hướng ngược nhau của C và D có chung ảnh trung bình chính xác về toán học và giữ cùng biên độ Fourier. Phần dư của C so với D chỉ giữ phần dương của hiệu xác suất theo từng từ rồi chuẩn hóa tổng về 1. Một sketch Q chấm trực tiếp với một photo như [đã định](COHERENT_SHIFT_PROTOCOL.md). Xem thêm [đối chứng ẩn vị trí](LAYOUT_RECOVERY_RESULTS.md).

| Cách tính | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|P376 gốc và tô|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|
|Chỉ dịch C|76,950 / 82,450 / 7,412 / 78,095|75,425 / 73,651 / 5,948 / 43,707|
|Đảo dấu pha từng tần số D|40,919 / 69,448 / 2,475 / 19,686|67,716 / 58,113 / 1,946 / 17,798|
|Dư D so với D′|31,285 / 65,211 / 1,474 / 12,650|64,746 / 52,608 / 1,166 / 12,123|
|Dư gốc so với D|76,077 / 81,971 / 7,017 / 71,921|75,090 / 72,992 / 5,081 / 35,844|
|Xác suất dư, xếp lại theo C|77,014 / 82,243 / 7,476 / 76,341|75,306 / 73,611 / 5,861 / 42,515|
|Dư C so với D|76,643 / 82,181 / 7,434 / 76,058|75,199 / 73,370 / 5,640 / 41,314|

Phần dư D so với D′ có hạng trung bình của ảnh đúng đầu tiên rất thấp, nhưng mAP@all Ext-1 chỉ đạt 31,29. Cả D và D′ đều là biến đổi trên ảnh thật. Chúng có chung trung điểm, còn thông tin ảnh gốc và đi qua cùng encoder phi tuyến. Dòng này không phải điểm ngẫu nhiên. Chưa biết giảm tỷ lệ trắng do tìm được đúng ảnh khó hay do danh sách trộn nhiều lớp hơn.

## Giả thuyết về tên đúng

Khoảng cách biến thiên toàn phần giữa C và D đạt 0,618 / 0,595. Sau lọc, 94,81% / 93,91% photo giữ nguyên từ đứng đầu C. Gán dãy xác suất vừa lọc theo thứ tự của C cho điểm cao hơn phép lọc, chênh phép lọc trừ đối chứng −0,37 [−0,76, −0,06] / −0,11 [−0,24, 0,01]. Trong 15.700 / 10.828 photo có tên đơn, xác suất trung bình của đúng tên tăng từ 0,1006 / 0,0845 lên 0,1409 / 0,1194. Tuy nhiên tỷ lệ tên này trong 32 từ đầu giảm từ 85,34% / 77,99% xuống 82,90% / 75,06%. Phạm vi hỗ trợ của từ bị thu hẹp, có 5,40% / 8,36% photo mất hẳn xác suất của tên đó.

Nhóm C trong [phân rã lỗi](INVERSION_TERMS_RESULTS.md) gồm những cặp mà riêng hai tên đã ưu tiên ảnh đúng nhưng bị các từ khác làm sai. Cố định phân nhóm theo P376 ban đầu. Chi phí của nhóm là 8,09 / 5,08 điểm ở P376, 7,92 / 4,78 khi dịch, 8,40 / 5,11 sau lọc. Riêng nhóm chỉ photo có tên thật trong top 32, chênh chi phí sau lọc so P376 là +0,17 [−0,03, 0,41] / +0,03 [−0,10, 0,18]. Không thấy bằng chứng sửa đúng loại lỗi dự đoán.

## Kiểm chứng và hạn chế

- 355.824 lượt mã hóa từ 29.652 vị trí photo ở hai gallery, 12 lượt mỗi photo gồm 4 lượt D′ chỉ cho đối chứng, giữ trùng. Tách riêng kiểm tra. Chạy A100 qua training-free.ipynb, 10 luồng đọc, 9 tiến trình KD. Từ thư mục đầu ra, PYTHONPATH trỏ ab_src, chạy `python -u ../patchstudy/coherent_encode.py` rồi `python -u ../patchstudy/coherent_grade.py`. Dùng cache gốc như [thí nghiệm trước](FP_ADMISSION_RESULTS.md). Xác thực SHA-256 của pixel và cache.
- Mã dịch dấu cho phần lẻ được đối chiếu với nhân Fourier trực tiếp trên bốn photo đầu mỗi tập, chênh tối đa 0,000131 trên thang 0–255. Đo mọi photo, độ lệch giữa hai tổng ảnh đối xứng tối đa 0,000031, chênh RMS so ảnh gốc dưới 0,000017. Để giữ các đẳng thức, không cắt mức màu. Trung bình 14,68% / 15,02% giá trị kênh RGB của D ra ngoài 0–255. Không tách được ảnh hưởng do đó, tương phản cục bộ, ảnh kép và biên tuần hoàn. Không kết luận về vai trò duy nhất của hình dạng.
- Dựng lại từ pixel trên 12 cặp mỗi tập khi thêm, bỏ, lặp và đảo ảnh, thêm cả ảnh mạnh và thay các sketch khác. Lệch điểm tuyệt đối dưới 5,73×10⁻⁷. Đối chiếu KD-SBIR đủ 9 hàng, 14.179 / 12.694 sketch trên toàn gallery. Chênh tuyệt đối AP và P dưới 0,000022 điểm. Trắng tính ở 200 ảnh đầu. Phá hòa seed 42, khoảng 95% từ 10.000 lượt bootstrap ghép lớp. Cả hai tập phát triển đều đã được xem nhiều lần. Không dùng TU-Berlin.
