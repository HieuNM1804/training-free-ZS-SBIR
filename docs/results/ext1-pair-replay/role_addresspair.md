# Ưu tiên chung của photo không giải thích hết chênh lệch ghép cặp

19/12/2026 · Ext‑1 phát triển · T4 · `research/shared-competition-readout` trên `4922e206`. [Thiết kế](role_addresspair-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/role_addresspair.py) · [Đối chứng giải tích](../../../experiments/ext1_pair_replay/check_role_addresspair.py) · [Phân tích CPU](../../../experiments/ext1_pair_replay/role_addresspair_report.py) · [Bảng](role_addresspair.txt) · [NPZ](role_addresspair.npz).

## Thiết kế phép đo

Xét hai sketch q và t vẽ từ hai nguồn p và n khác nhau cùng lớp. Sau khi trích từng ảnh độc lập, đặt u = s(q,p) − s(q,n) và v = s(t,n) − s(t,p) với s là tích vô hướng trước biến đổi trong evaluator. Xét 123.750 cặp nguồn cùng lớp, cân đều mỗi cặp rồi mọi tổ hợp sketch của cặp đó. Tính ba đại lượng, mỗi lần hòa tính nửa.

- Xác suất một sketch thích đúng nguồn của nó.
- Xác suất u + v > 0, tức ghép hai cặp đúng thay vì chéo. Mọi hạng cộng chỉ phụ thuộc photo hoặc chỉ phụ thuộc sketch đều triệt tiêu. Không triệt tiêu một hệ số nhân phụ thuộc photo. Thay thang đo phi tuyến có thể đổi dấu tổng.
- Xác suất u > 0 sau khi trừ chênh lệch trung bình hai cột p,n tính trên 98 nguồn còn lại trong lớp. Cân đều nguồn. Đây là thống kê dùng nhãn chỉ trong chẩn đoán.

Gọi O là đọc R gốc, X là hoán vị các cặp attention và value trong từng head. [Hai phép sắp theo attention](role_reindex.md) phụ thuộc từng ảnh. Hai đối chứng còn lại dùng hoán vị trong từng nhóm vị trí đối xứng của lưới, cố định theo head và giống hệt cho tất cả ảnh cả hai miền ở mỗi seed. Tất cả các lần đo mã hóa đầy đủ 14.179 sketch, 17.100 photo và giữ các bản trùng. Chỉ sau trích xuất mới lấy 2.500 nguồn có sketch để đo liên kết. Không dùng cặp thứ hai trong hệ thống truy hồi.

## Hiệu khi khôi phục photo trừ hiệu khi khôi phục sketch

Đo XO − OX, ký tự đầu chỉ sketch. Đơn vị điểm phần trăm, CI95 ghép 25 lớp, 5.000 lần seed 42. Cột cuối là độ dịch biểu diễn trung bình 1 − cos so với gốc ở sketch và photo nguồn.

| Phép đổi | Thắng nguồn | Ghép hai cặp | Trừ ưu tiên ở 98 nguồn khác | Độ dịch sketch / photo |
|---|---:|---:|---:|---:|
| Sắp cả 49 ô |+1,430 [1,134, 1,724]|+1,377 [1,036, 1,724]|+1,014 [0,757, 1,278]|0,146 / 0,187|
| Sắp trong 10 nhóm |+0,501 [0,343, 0,670]|+0,542 [0,347, 0,746]|+0,428 [0,276, 0,580]|0,045 / 0,067|
| Cố định seed 42 |+0,871 [0,606, 1,144]|+0,919 [0,687, 1,162]|+0,698 [0,515, 0,882]|0,154 / 0,167|
| Cố định seed 43 |+0,949 [0,683, 1,215]|+1,088 [0,824, 1,358]|+0,829 [0,619, 1,046]|0,164 / 0,175|

Xác suất thắng đơn bằng 1 trừ nửa xác suất hai sketch cùng thích một photo trừ xác suất cả hai sai, với phá hòa độc lập. Khi sắp cả 49 ô, chênh đơn +1,430 tách thành +1,628 do ít cùng thích một ảnh và −0,198 do cả hai sai nhiều hơn. Chênh ghép cặp vẫn dương khi triệt tiêu thiên lệch cộng riêng từng ảnh. Như vậy một thiên lệch cộng không giải thích hết kết quả. Cùng một hoán vị vẫn dịch vector photo nhiều hơn sketch ở cả hai seed. Chưa đồng nhất mức độ can thiệp trong không gian biểu diễn, chưa quy được chênh lệch cho thông tin riêng của photo.

## Kết quả ngược khi can thiệp đồng thời hai miền

| Điều kiện đối xứng | Thắng nguồn (%) | Ghép hai cặp (%) | Thay đổi ghép cặp so gốc [CI95] |
|---|---:|---:|---:|
| OO |62,376|71,825|0|
| XX sắp cả 49 ô |61,414|70,143|−1,682 [−2,014, −1,332]|
| XX sắp trong 10 nhóm |61,957|71,107|−0,718 [−0,880, −0,557]|
| XX cố định seed 42 |63,176|73,563|+1,738 [1,132, 2,384]|
| XX cố định seed 43 |63,169|73,538|+1,713 [1,094, 2,375]|

Phép sắp phụ thuộc ảnh làm kém đi. Hoán vị cố định lại giúp phân biệt nguồn. Do đó **chưa thể khẳng định ghép đúng địa chỉ vật lý trong từng ảnh luôn là yếu tố quyết định**. Có thể việc giữ một quy ước chung giữa hai miền, hoặc việc thay đổi phân bố độ dài sau gộp, cũng quan trọng. Hai seed không đại diện cho mọi hoán vị. [Kiểm tra mAP trên đủ gallery](role_addressclass.md) là phép đo khác.

Sai số lớn nhất so tổng từng head ban đầu là 2,67 × 10⁻¹⁵. Chênh chỉ số thắng nguồn với [hạng gốc](role_reindex.txt) và chênh ghép cặp với [lần chạy trước](role_pairrecover.md) đều dưới 0,00014 điểm phần trăm. Kiểm tra bằng tensor tổng hợp cho số sketch mỗi nguồn không đều, điểm hòa, cột có thiên lệch lớn và hiệu ứng cộng theo hàng hoặc cột.
