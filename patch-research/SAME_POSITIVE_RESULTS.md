# Ảnh đúng có FP cao mất lợi thế khi chia cho khối lượng từ của photo

[Thiết kế e1c5eb61](SAME_POSITIVE_PROTOCOL.md) · [Mã fb015034](patchstudy/same_positive.py) · [Ext-1](patchstudy/same_positive_1.json) · [Ext-2](patchstudy/same_positive_2.json)

Giữ đúng từng photo trong hai nhóm sau chấm. Nhóm đầu gồm 100 photo đúng có cosine FP cao nhất cho từng sketch, nhóm sau chứa toàn bộ ảnh đúng còn lại. Khi thay P376 bằng [bộ C](CORE_COMPETITION_RESULTS.md), **precision tại hạng của những photo nhóm đầu thay đổi kém hơn nhóm sau 2,36 [0,56, 4,19] / 3,00 [1,08, 4,79] điểm**. Xu hướng cùng dấu ở 23/25 và 18/21 lớp. Đây là phân tích trên các ảnh đã biết đúng, không dùng việc biết ảnh nào đúng khi chấm.

| Đại lượng khi thay đổi điểm | Nhóm đầu Ext-1 | Còn lại Ext-1 | Nhóm đầu Ext-2 | Còn lại Ext-2 |
|---|---:|---:|---:|---:|
| Cosine FP trung bình | 0,576 | 0,424 | 0,526 | 0,380 |
| Thay đổi precision tại hạng của ảnh | −0,44 | +1,91 | −2,54 | +0,46 |
| Số ảnh sai đứng trước tăng thêm | +21,27 | −165,61 | +51,33 | −50,07 |
| Thay đổi log(1 + số ảnh sai đứng trước) | +0,020 | −0,234 | +0,143 | −0,064 |
| Bỏ từ ngoài C, log U/(U+V) | −1,338 | −1,584 | −1,939 | −2,080 |
| Chia cho khối lượng photo, −log b | +2,176 | +2,748 | +2,583 | +2,911 |
| Tổng thay đổi log điểm | +0,838 | +1,164 | +0,645 | +0,831 |

U và V là phần khớp trong và ngoài C. Phần bỏ từ cho nhóm đầu lợi thế +0,246 [0,137, 0,360] / +0,142 [0,027, 0,260] log điểm. Chia cho khối lượng b của C trên photo làm chênh −0,571 [−0,785, −0,370] / −0,328 [−0,543, −0,133]. Tổng −0,326 [−0,507, −0,141] / −0,187 [−0,353, −0,027]. Đây là đẳng thức ở log điểm. Các thay đổi precision phụ thuộc cả điểm của ảnh sai.

## Đối chứng

Khi trừ chênh ở hai nhóm ngẫu nhiên cùng số lượng, phần thay đổi log(1 + số ảnh sai đứng trước) ở nhóm FP cao so với phần còn lại là +0,253 [0,048, 0,442] / +0,208 [0,009, 0,374]. Với số ảnh sai thô, CI của Ext-2 chứa 0. Chênh precision sau đối chứng ngẫu nhiên là −2,36 [−4,20, −0,56] / −3,01 [−4,78, −1,11]. Khi bỏ các lớp chung khỏi thống kê, chênh precision trước trừ ngẫu nhiên là −2,58 / −3,49. FP, Q và B cùng sinh từ một encoder, việc ghép theo FP có thể phản ánh cả mức dễ của cặp.

Dùng A100 qua training-free.ipynb, phân nhóm ngẫu nhiên và bootstrap 10.000 lần ghép lớp với seed 42. Sai số đối chiếu công thức log và tính lại AP@all từ hai nhóm dưới 5e−14. AP@all của P376 và C là 76,442 / 78,017 trên Ext-1, 68,154 / 68,058 trên Ext-2. Xem [đánh giá đầy đủ](RANKING_DEPTH_RESULTS.md) cho mAP@200 chính, P@K, tỷ lệ trắng, hạng đầu và xác minh KD. Không có điểm phương pháp mới trong hậu kiểm này.

Thứ tự cột JSON gồm cosine FP, số ảnh sai đứng trước theo P376 rồi C, hiệu số, hiệu log(1 + số sai), precision P376 rồi C, hiệu precision, log U/(U+V), −log b, tổng hai thành phần, log P376 và log U/b. Bốn hàng means là nhóm FP cao, phần còn lại, nhóm ngẫu nhiên và phần còn lại của nhóm ngẫu nhiên. Tất cả lấy trung bình theo sketch.
