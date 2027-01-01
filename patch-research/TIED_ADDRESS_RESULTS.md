# Một byte ở cả hai đầu, phần lớn tổn thất nằm ở photo

[Giao thức eeb62f08](TIED_ADDRESS_PROTOCOL.md) · [Mã cac2ddb0](patchstudy/tied_address.py) · [Ext-1](patchstudy/tied_address_1.json) · [Ext-2](patchstudy/tied_address_2.json)

**Nén sketch mất 0,79 / 0,27 điểm. Nén photo mất 4,99 / 5,16 điểm.** Các con số là trung bình của hai thứ tự thay thế, chênh AP ghép với cả hai phía dùng 256 tọa độ. Ở Ext-2, khi photo đã nén, giữ nguyên vector sketch hầu như không thay đổi mAP. Lợi ích tiềm năng lớn nhất là giữ khả năng phân biệt giữa các ảnh có cùng từ mạnh nhất.

| Điểm tra bảng và đối chứng | Ext-1 | Ext-2 |
|---|---:|---:|
| FP | 69,16 | 64,69 |
| P376 | 76,44 | 75,32 |
| Cả hai dùng 256 tọa độ | 84,22 | 77,49 |
| Sketch một ID | 83,42 | 76,95 |
| Photo một ID, dùng trung bình nhóm | 79,22 | 72,06 |
| Photo một ID, đọc trực tiếp điểm sketch tại ID | 75,24 | 72,14 |
| Hai ID, chỉ xét bằng nhau | 46,08 | 55,98 |
| Hai ID, cosine của hai từ | 69,28 | 70,96 |
| Hai ID, bảng trung bình nhóm | 78,44 | 72,06 |
| Nhãn chọn bảng có AP cao nhất | 92,28 | 92,39 |
| Xếp theo tỷ lệ ảnh đúng thật trong nhóm | 92,54 | 92,59 |

Hai dòng cuối là chẩn đoán có nhãn. Ảnh cùng ID luôn đồng điểm. Ở Ext-2, với lớp window, chọn một bảng theo sketch khi chưa nén photo cho 83,52, nén photo còn 39,69 và ngay cả bảng có AP tốt nhất theo nhãn cũng chỉ đạt 44,70. Ở Ext-1, pineapple và umbrella mất lần lượt 18,42 và 15,82 khi thêm bước nén photo. Các lớp này chọn hậu kiểm.

Trên 256 địa chỉ khả dụng, photo chỉ dùng 91 / 56. Nhóm lớn nhất có 882 / 961 ảnh. Tỷ lệ photo trùng lớp phổ biến nhất trong nhóm là 94,17% / 88,42%. Việc các nhóm lớn chứa nhiều ảnh cùng lớp chưa giải thích hết mức giảm vì AP nhạy với những ảnh đầu tiên. Bảng trung bình vượt FP +9,28 [5,89, 12,86] / +7,37 [1,00, 13,44] nhưng kém P376 ở Ext-2. So với cosine hai từ, chênh +9,16 [3,58, 15,54] / +1,10 [0,34, 2,02].

## Độ bất định và chi phí

Đổi seed phá hòa 42–46 làm mAP hai ID dao động 78,32–78,52 / 71,57–72,38. Độ lệch chuẩn AP trung bình mỗi sketch là 0,49 / 1,67. Khoảng 95% ghép theo lớp trên trung bình năm lượt cho tác động nén photo [−7,05, −3,22] / [−9,73, −1,94]. Tác động nén sketch [−1,29, −0,22] / [−1,76, 1,13]. Không tính nhiều lần thử. [Hashing as Tie-Aware Learning to Rank](https://openaccess.thecvf.com/content_cvpr_2018/papers/He_Hashing_as_Tie-Aware_CVPR_2018_paper.pdf) là tiền lệ về ảnh hưởng hòa hạng.

ID photo một byte, ID sketch một byte. Cần thêm ma trận chọn từ, 256 vector từ và bảng điểm 91 × 256 / 56 × 256 cho ID có sử dụng, ánh xạ chỉ mục và ID photo. Đây là đo AP bằng bảng tương đương giải mã. Chưa đo gói nhị phân triển khai.

Nhánh research/sketch-tied-address, A100-SXM4-40GB qua training-free.ipynb. [Chuẩn bị như lần trước](ONE_ADDRESS_RESULTS.md), chạy tied_address.py. by_class có số sketch, AP hai ID, FP, P376, đầy đủ 256, một ID sketch, một ID photo dùng trung bình, đọc trực tiếp, hai chẩn đoán. Không dùng TU-Berlin.
