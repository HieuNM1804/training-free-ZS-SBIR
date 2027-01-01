# Lật ngang không chỉ ra lúc nào nên chọn FP

[Giao thức 405436bf](MIRROR_RELIABILITY_PROTOCOL.md) · [Mã hóa 3af851be](patchstudy/mirror_encode.py) · [Phân tích 64d50cb8](patchstudy/mirror_reliability.py) · [Ext-1](patchstudy/mirror_reliability_1.json) · [Ext-2](patchstudy/mirror_reliability_2.json)

**Dừng bộ chọn theo độ ổn định.** Với các sketch có chênh AP tuyệt đối từ 5 điểm, so cặp trong cùng lớp cho AUC 48,12% [41,07, 55,32] và 49,02% [43,43, 55,23]. Dấu chênh lệch khoảng cách Bhattacharyya chỉ chọn FP cho 3/14.179 và 5/12.694 sketch. Hai thang đo còn lệch nhau, song kết quả AUC cho thấy thay ngưỡng đơn thuần cũng thiếu căn cứ.

| Điểm dự báo FP thắng | Ext-1 AUC trong lớp (%) | Ext-2 AUC trong lớp (%) |
|---|---:|---:|
| Bất ổn từ trừ bất ổn thị giác | 48,12 | 49,02 |
| Bất ổn từ | 51,92 | 51,95 |
| Ổn định FP | 47,73 | 48,69 |
| Entropy từ | 48,37 | 47,68 |
| Bất ổn góc Q theo thước đo cầu | 52,93 | 51,01 |
| So Q và FP cùng đo qua từ | 45,63 | 50,98 |
| So Q và FP cùng đo trên cầu | 48,73 | 48,86 |

Nhóm rộng có 1.036 / 1.700 sketch FP thắng, 5.385 / 5.407 sketch P376 thắng, 25 / 20 lớp có đủ hai phía. Lấy một phiếu mỗi lớp. Trừ AUC entropy, chênh −0,25 [−13,11, +12,41] / +1,34 [−9,96, +13,86]. Khoảng ghép lớp 95%, 10.000 lần seed 42.

Ở [nhóm A và B](CONFLICT_BOUNDS_RESULTS.md), AUC trong lớp tăng tới 67,96% / 89,58%, nhưng chỉ có 9 / 4 lớp có hai phía, trong đó nhiều lớp có đúng một truy vấn ở một phía. Riêng Ext-2 nhóm có lớp chung chỉ gồm 23 và 12 truy vấn. AUC mọi cặp, cho phép khác lớp, là 58,20% / 48,86%. Bộ chọn theo dấu dùng P376 cho toàn bộ hai nhóm. Không lấy mức cao có điều kiện làm lý do tiếp tục.

## Cận khi chỉ được chọn một bảng cho toàn truy vấn

Từng ô gồm mAP, P@100 hoặc P@200, tỷ lệ trắng ở top 200 và hạng đúng đầu tiên từ 1. Hàng cuối chọn theo AP thật sau khi chấm, giữ P376 khi bằng điểm. Đó là cận trên mAP trong họ chọn đúng một trong hai bảng có sẵn, các chỉ số phụ không được tối ưu riêng.

| Quyết định | Ext-1 @all | Ext-2 @200 |
|---|---|---|
| FP | 69,159 / 76,85 / 3,51 / 38,05 | 64,692 / 61,53 / 2,60 / 21,01 |
| P376 | 76,442 / 82,22 / 7,03 / 74,09 | 75,322 / 73,29 / 5,29 / 38,08 |
| Dấu độ bất ổn | 76,441 / 82,22 / 7,03 / 74,09 | 75,323 / 73,29 / 5,29 / 38,08 |
| Dùng nhãn chọn hậu kiểm | 77,772 / 84,00 / 4,85 / 53,51 | 78,446 / 75,70 / 1,44 / 16,80 |

Cận tăng so P376 là +1,33 [0,75, 2,17] / +3,12 [2,05, 4,35]. Cận này không áp dụng khi thiết kế một điểm mới cho từng cặp.

Tái lập bằng training-free.ipynb trên A100, 10 worker. Lật từng sketch trong cùng lượt tính lại FP và Q, không lật photo. Sai lệch lớn nhất ở đầu đọc gốc dưới 2,3e−6, khi tách sketch lật ra đọc riêng dưới 1e−6. Xem [mã hóa Ext-1](patchstudy/mirror_encode_1.json) và [Ext-2](patchstudy/mirror_encode_2.json). Điểm dự báo tính riêng lệch dưới 4e−15, mọi thứ hạng được chọn khớp bảng tương ứng theo các chỉ số từng truy vấn. Không dùng TU-Berlin.
