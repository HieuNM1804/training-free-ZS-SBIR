# Trên ba lớp chung còn tên, đổi thước đo giải thích gần hết mức đảo dấu

[Giao thức ec2d5aa7](COMMON_SPLIT_PROTOCOL.md) · [Mã e6f15e92](patchstudy/common_split.py) · [Kết quả hai gallery](patchstudy/common_split_both.json)

Giữ nguyên **2.231 sketch, 2.205 photo chung** và toàn bộ ảnh đúng của mỗi truy vấn. Chấm độc lập với hai gallery đầy đủ 17.100 / 12.552 ảnh. D là mAP trên [1.363 từ chung C](CORE_COMPETITION_RESULTS.md) trừ P376. Hai cột giữa và hai cột cuối dùng cùng thứ hạng trong mỗi gallery, chỉ thay mức cắt khi đánh giá.

| Lớp | Số sketch | Ext-1 D@all | Ext-1 D@200 | Ext-2 D@all | Ext-2 D@200 |
|---|---:|---:|---:|---:|---:|
| scissors | 558 | +3,11 | −1,60 | +4,31 | −1,60 |
| tree | 533 | +1,73 | −3,41 | −0,22 | −2,80 |
| wheelchair | 542 | +3,30 | −1,68 | +3,32 | −1,81 |
| windmill | 598 | −37,83 | −30,01 | −34,46 | −27,20 |
| Ba lớp còn tên | 1.633 | +2,72 | −2,22 | +2,50 | −2,06 |

Trong ba lớp còn tên, từ giao thức Ext-1 sang Ext-2, D đổi −4,78 điểm. Lấy trung bình hai thứ tự đổi gallery và thước đo, phần do mức cắt là −4,75 [−5,30, −3,86], phần do gallery −0,03 [−0,67, +0,60]. **Cắt từ có thể làm hạng sâu tốt lên dù hạng đầu tệ đi.** P@100 trên cùng ba lớp giảm 1,79 / 1,73 điểm, trong khi P@200 chỉ giảm 0,25 / 0,31 điểm. Hạng đúng đầu trung bình xấu đi 10,40 / 2,44 vị trí. AP@200 chuẩn KD dùng số ảnh đúng trong 200 làm mẫu số nếu có trúng, nên thay đổi thước đo vừa thay phạm vi tính vừa thay mẫu số.

Khi tính cả windmill bị mất tên, D đổi −0,65 [−4,96, +6,99]. Phần thước đo −1,46 [−5,18, +4,62], phần gallery +0,81 [−0,36, +2,36]. Không suy rộng kết luận của ba lớp sang 46 lượt lớp của hai tập. Đây là phân tích có chủ đích sau khi đã thấy ba lớp đảo dấu. Bootstrap theo 3 hoặc 4 lớp chỉ cho ít tổ hợp độc lập, 10.000 lượt seed 42.

## Tất cả bốn lớp chung

| Gallery | Điểm | mAP@all | mAP@200 | P@100 | P@200 | Trắng (%) | Hạng đầu |
|---|---|---:|---:|---:|---:|---:|---:|
| Ext-1 | FP | 70,06 | 81,12 | 80,53 | 78,15 | 2,73 | 25,83 |
| Ext-1 | P376 | 75,37 | 84,05 | 83,48 | 81,93 | 5,83 | 47,14 |
| Ext-1 | U | 59,13 | 70,01 | 67,47 | 63,62 | 13,81 | 117,99 |
| Ext-1 | C | 67,22 | 74,38 | 73,76 | 71,43 | 7,58 | 50,88 |
| Ext-2 | FP | 71,10 | 81,40 | 80,88 | 79,15 | 2,02 | 17,03 |
| Ext-2 | P376 | 78,14 | 85,89 | 85,59 | 84,83 | 4,80 | 33,21 |
| Ext-2 | U | 64,84 | 74,06 | 72,88 | 70,70 | 9,95 | 72,71 |
| Ext-2 | C | 70,74 | 77,09 | 76,75 | 75,39 | 3,68 | 28,87 |

U giữ nguyên chuẩn của từ điển đầy đủ rồi chỉ lấy phần khớp trong C. Các giá trị ở đây dùng riêng nhóm giao. Kết quả benchmark chính không đổi.

## Kiểm chứng

Qua training-free.ipynb, A100, 10 worker, SHA đường dẫn trùng khớp, mọi embedding chung khớp chính xác. Điểm giữa các cặp chung sai khác tối đa 3,34e−16 khi đổi gallery. Hậu kiểm phá hòa theo đường dẫn giữ nguyên chỉ số từng truy vấn với P376 và C. FP có thay đổi tối đa 0,016 điểm AP@200 trên một truy vấn. Tái hiện bằng hàm metric_batches của evaluator KD-SBIR trên mọi hạng P376 và C ở hai mức cắt, sai số mỗi truy vấn dưới 0,000018 điểm. Dùng điểm thứ hạng đơn điệu duy nhất để bảo toàn cách phá hòa đã chọn, không dùng các giá trị này trong hàm đối sánh. Thí nghiệm này không thay thế kiểm tra từ RGB khi có phương pháp mới.
