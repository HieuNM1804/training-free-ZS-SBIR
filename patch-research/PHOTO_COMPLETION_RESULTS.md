# Phân bổ lại các từ yếu bằng FP làm giảm điểm ở cả hai split

[Thiết kế c0928b76](PHOTO_COMPLETION_PROTOCOL.md) · [Mã 18b1cfc9](patchstudy/photo_completion.py) · [Ext-1](patchstudy/photo_completion_1.json) · [Ext-2](patchstudy/photo_completion_2.json)

**Dừng thay xác suất ngoài 16 từ đầu của B bằng xác suất FP có trần.** So P376, chênh −0,60 [−1,25, +0,04] / −1,26 [−1,89, −0,61] điểm mAP. So FP, +6,69 [4,66, 8,80] / +9,37 [5,44, 13,52]. Lợi ích so FP đã có từ đối chứng P376.

| Phép chấm | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP cosine|69,16 / 76,85 / 3,51 / 38,05|64,69 / 61,53 / 2,60 / 21,01|
|P376, photo B|76,44 / 82,22 / 7,03 / 74,09|75,32 / 73,29 / 5,29 / 38,08|
|Đổi cả photo sang H|78,22 / 80,77 / 7,04 / 74,40|73,42 / 72,07 / 6,59 / 47,01|
|Giữ 16 từ B, còn lại H có trần|75,85 / 81,57 / 7,28 / 73,73|74,06 / 71,76 / 5,61 / 43,15|
|Bỏ trần|74,84 / 78,93 / 5,92 / 56,85|68,29 / 67,10 / 4,31 / 33,33|
|Đổi thứ tự theo H, giữ phổ B|76,90 / 82,14 / 7,23 / 73,03|75,03 / 72,86 / 5,36 / 40,82|
|Đổi phổ, giữ thứ tự B|75,90 / 81,75 / 7,04 / 74,35|74,63 / 72,57 / 5,33 / 38,58|
|Giữ 16 từ H, còn lại B có trần|78,06 / 80,96 / 7,12 / 75,08|73,68 / 72,29 / 6,61 / 47,47|
|Giữ 16 từ B, còn lại đều|75,14 / 82,52 / 7,10 / 70,61|75,81 / 73,58 / 5,14 / 36,83|
|Trung bình phân bố B và H|78,88 / 81,48 / 7,07 / 74,73|74,43 / 73,24 / 6,27 / 45,37|
|Trung bình logit B và H|79,14 / 81,44 / 7,18 / 74,46|74,10 / 72,92 / 6,60 / 46,28|
|P376 với hai bản sketch|77,86 / 84,11 / 5,92 / 59,32|78,10 / 76,07 / 4,88 / 34,87|

Tất cả hàng qua từ dùng cùng Q trên một sketch, trừ hàng cuối lấy trung bình hai lần đọc [gốc và tô](FILL_CHOICE_RESULTS.md). H và B cùng dùng attention cuối với query cố định trên 49 patch photo. H chỉ đọc thông điệp patch như FP. B giữ thêm residual, bias và MLP như P376. Trắng là phần trăm truy vấn không tìm được ảnh đúng trong 200 ảnh đầu.

## Kiểm định cơ chế

- Số từ ngoài 16 vị trí đầu bị chặn tại xác suất thứ 16 trung bình 92,52 / 98,90 trên mỗi photo. 100% photo có từ bị chặn. Đảo chiều chỉ có 5,27% / 5,85% photo bị chặn. Điều kiện trên thứ hạng không đủ để bảo toàn dạng phân bố B.
- Giữ thứ tự H bên ngoài 16 nhưng trả về đúng dãy xác suất B tốt hơn phép thử 1,05 [0,56, 1,60] / 0,97 [0,48, 1,45]. Riêng thay thứ tự so P376 cũng chỉ +0,45 / −0,30. Trung bình logit hơn phép thử 3,29 [1,69, 5,05] / 0,04 [−2,04, 1,89]. Chưa có lý do giữ phép chiếu.
- Với đúng 100 photo cùng lớp FP chấm cao nhất mỗi sketch, precision tại các hạng của chúng giảm 0,64 [0,20, 1,09] / 1,23 [0,59, 1,88] so P376. Với các photo đúng còn lại, chênh −0,58 [−1,29, 0,13] / −1,13 [−2,01, −0,21]. Nhóm được chọn sau chấm và không tham gia truy hồi. Chỉ 2/217 và 3/161 truy vấn FP mạnh nhưng P376 trắng được phục hồi vượt mốc ngẫu nhiên. Chiều ngược lại giữ 38/51 và 72/91.
- Kiểm tra 16 cặp đơn lẻ và lô có thêm, bớt, đảo, lặp cả hai phía từ vector mã hóa. Sai số tuyệt đối tối đa 1,24 × 10⁻¹⁵. So phân đôi tìm hệ số trên 51 photo, lệch tối đa 1,31 × 10⁻¹⁷. Sai số từng truy vấn so KD-SBIR dưới 0,000022 điểm trên 8 cấu hình trong khóa kd. Xếp hạng ổn định theo hoán vị seed 42. Các đối chứng phụ dùng cùng hàm đo. Bootstrap ghép lớp 10.000 lượt seed 42, không hiệu chỉnh nhiều phép thử. Chưa kiểm tra lại pixel đầu cuối cho cơ chế bị loại.

Chạy python -Bu ../patchstudy/photo_completion.py trong thư mục kết quả của training-free.ipynb, với đầu vào [direct_core](patchstudy/direct_core.py), [fill_choice_encode](patchstudy/fill_choice_encode.py) và tf_sbir trong PYTHONPATH. SHA đầu vào, bộ nhớ, mAP từng lớp và các độ lệch trong JSON. A100 40 GB, 4 luồng kiểm tệp, 8 worker chấm KD. Không dùng TU-Berlin.
