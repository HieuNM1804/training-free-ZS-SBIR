# P376 tăng AP nhưng bỏ lỡ một phần sketch mà FP nhận ra

[Giao thức 41b0bd9c](DIRECT_GAP_PROTOCOL.md) · [Nạp đặc trưng và kiểm tra cặp](patchstudy/direct_core.py) · [Phân tích 9ba8f28d](patchstudy/direct_gap.py) · [Ext-1](patchstudy/direct_gap_1.json) · [Ext-2](patchstudy/direct_gap_2.json)

**Thay phép so khớp qua từ vừa là nguồn tăng mAP lớn nhất vừa là nguồn tăng tỷ lệ không có kết quả đúng lớn nhất** trong ba yếu tố đã đo. Giữ cùng hai vector Q và B, chuyển từ tích vô hướng trực tiếp sang phân bố từ của P376 làm tỷ lệ trắng top 200 tăng từ 3,63% lên 7,03% và từ 2,53% lên 5,29%. Đây là chẩn đoán thực nghiệm. P376 là đối chứng kế thừa.

| Mã | Sketch | Photo | So khớp | Ext-1 mAP@all | Trắng (%) | Ext-2 mAP@200 | Trắng (%) |
|---|---|---|---|---:|---:|---:|---:|
| 0 | FP | FP | Cosine | 69,16 | 3,51 | 64,69 | 2,60 |
| 1 | Q | FP | Cosine | 59,14 | 3,14 | 62,16 | 2,25 |
| 2 | FP | B | Cosine | 67,66 | 3,77 | 63,18 | 2,61 |
| 3 | Q | B | Cosine | 53,41 | 3,63 | 59,13 | 2,53 |
| 4 | FP | FP | 32.875 từ | 76,99 | 7,55 | 65,45 | 9,59 |
| 5 | Q | FP | 32.875 từ | 78,22 | 7,04 | 73,42 | 6,59 |
| 6 | FP | B | 32.875 từ | 77,97 | 8,68 | 69,11 | 11,70 |
| 7 | Q | B | 32.875 từ | 76,44 | 7,03 | 75,32 | 5,29 |

Q là CLS dùng query tự nhiên trên 49 patch, B là query cố định từ CLS khởi tạo trên 49 patch, cả hai giữ residual và MLP. FP dùng thông điệp patch từ query cố định, bỏ các nhánh phụ như [mã tham chiếu](patchstudy/ce_readouts.py). Mỗi phân bố dùng softmax ở hệ số 90. Lấy trung bình sáu thứ tự can thiệp, tác động của so khớp qua từ lên mAP là +15,18 [11,98, 18,58] / +8,51 [3,17, 14,38] và lên tỷ lệ trắng là +3,95 [2,82, 5,17] / +5,49 [2,32, 9,49] điểm phần trăm. Riêng đổi cách đọc sketch có tác động lên mAP −6,02 / +1,88 và đổi photo −1,88 / +0,24. Có tương tác, các con số là cách phân bổ chênh lệch trên đúng 8 cấu hình, không phải mức tăng cố định ở mọi điều kiện.

## Một ảnh đúng trong top 200 có đủ để kết luận FP nhận ra đối tượng?

| Tình huống | Ext-1 | Ext-2 |
|---|---:|---:|
| Cả hai có ảnh đúng | 13.079 | 11.876 |
| Cả hai không có ảnh đúng | 395 | 183 |
| Chỉ FP có ảnh đúng | 602 | 488 |
| Chỉ P376 có ảnh đúng | 103 | 147 |
| Chỉ FP có ảnh đúng và vượt phân vị 95% ngẫu nhiên | 217 | 161 |
| Chỉ FP có ảnh đúng và có ít nhất 100 ảnh đúng | 40 | 15 |

Trong 602 / 488 trường hợp chỉ FP có ảnh đúng, FP có trung vị 7 / 7 ảnh đúng, trung bình 23,47 / 19,37, kỳ vọng khi lấy ngẫu nhiên 200 ảnh là 7,97 / 9,84. FP trải trên trung bình 10,19 / 8,48 lớp, P376 trên 4,11 / 3,86 lớp. Các lớp được đếm sau xếp hạng. Ở chiều ngược lại, chỉ P376 có ảnh đúng thì trung vị đạt 13 / 40 và tỷ lệ vượt phân vị ngẫu nhiên là 49,51% / 61,90%. Phân nhóm được chọn theo đầu ra, nên không suy ra những lượt dưới ngưỡng là do may mắn.

FP có hạng ảnh đúng đầu tiên trung bình 38,05 / 21,01 so với 74,09 / 38,08 của P376. Trung vị cả hai đều là 1. P376 tăng mAP +7,28 [4,90, 9,74] và +10,63 [6,72, 14,79] so với FP. Tỷ lệ trắng tăng +3,52 [2,20, 4,88] và +2,69 [0,82, 4,69] điểm phần trăm. Không thể kết luận FP hay P376 thắng ở mọi mặt.

## Tái lập và giới hạn

Nhánh research/direct-fp-p376 qua training-free.ipynb trên A100-SXM4-40GB. Dùng [cache chỉ gồm đặc trưng độc lập](WORD_GEOMETRY_RESULTS.md) với bốn worker kiểm SHA256. Chạy direct_gap.py, 512 sketch độc lập mỗi lô trên GPU. Không tính tâm hay quan hệ giữa các photo. Hoán vị 42 trước khi xếp ổn định. Tính cosine ở float32 và so từ ở float64. Trên 16 cặp đặc trưng mỗi split kiểm tra ở float64 cho cả 8 quy tắc khi chấm riêng, trộn, đảo thứ tự và nhân bản. Sai khác tuyệt đối lớn nhất dưới 4 × 10⁻¹⁵. Chưa phải kiểm tra lại từ RGB. Hàng 0 và 7 khớp điểm cũ trong 0,003. Khoảng ghép theo lớp 95% với 10.000 lượt seed 42, chưa hiệu chỉnh thử nhiều lần. Hai split dùng phát triển, chưa chấm TU-Berlin.

metrics lưu mAP, P@K, tỷ lệ trắng top 200, hạng đúng đầu tiên trung bình, số ảnh đúng và số lớp trung bình trong 200, trung vị hạng đúng đầu tiên. effects theo thứ tự sketch, photo, phép so khớp, mỗi yếu tố chứa mAP, tỷ lệ trắng, số ảnh đúng, hạng đúng đầu tiên. quantiles theo các phân vị 10, 25, 50, 75, 90% của số ảnh đúng, hạng ảnh đúng đầu tiên, AP và số lớp trong 200 ảnh.
