# P964–965 · Có nên bỏ tương tác của CLS và thông điệp patch?

**Loại.** Trên bộ ba P931b P376, loại sai phân hỗn hợp phía sketch đạt 40,00 [32,65, 47,75] / 46,85 [38,57, 55,94]% thắng. Sửa 381 / 213 và phá 581 / 243 thứ hạng. Chênh với đối chứng cùng góc trước LN cuối −7,80 / −3,05 điểm phần trăm, hai CI đều chứa 0. Điểm tự so 50%, không đảo thứ tự gốc. Không đủ bằng chứng rằng đây là tương tác gây lỗi. 1.000 / 476 bộ ba, không phải mAP. Bootstrap theo lớp 10.000 lần seed 42. T4 trích xuất 131,43 / 108,86 giây. Hậu kiểm 6,57 / 5,08 giây. [Kế hoạch](plan.md) · [Bảng](effects965.csv). Sau P931b chạy lần lượt p964 và p965 qua transfer.py abd630 MÃ launch và fetch.py MÃ, rồi report965.py.

## P966–969 · Kiểm tra theo dấu và góc

Tách đầu vào trước QuickGELU thành b + c + m, với b gồm hai bias, c là phần từ CLS và m từ bản cập nhật attention, giữ mẫu số LN₂ của tổng. Mỗi kênh có sai phân φ(b+c+m) − φ(b+c) − φ(b+m) + φ(b). Đặt về 0 phần này trong từng miền dấu, chiếu với trọng số của MLP. [Đăng ký](plan966.md) · [Bộ ba](effects967.csv) · [AP](effects968.csv) · [Góc](effects969.csv).

P967. Ở sketch P376, bỏ nhóm c≤0, m>0 chỉ thắng 46,55 / 49,05%. Chiều ngược lại đạt 62,95 / 54,62% trên các bộ ba nhưng ΔmAP P968 −0,018 / +0,217, CI đều chứa 0 trên mẫu 1.000 / 840. Cả hai không đạt. Bỏ nhóm c≤0,m≤0 làm mất 9,19 / 6,85 điểm. P969 kiểm soát góc bằng góc nhỏ nhất của bốn can thiệp ở từng sketch. Tổn thất còn 1,124 / 0,434 điểm. Chênh với ba hướng kia 1,104 [0,164, 2,031] / 0,348 [−1,711, 2,175]. Không qua cả hai. Góc lớn là yếu tố gây nhiễu. Không khẳng định cơ chế đặc thù. Sai số cosine dưới 3,5e-8. Bootstrap ghép lớp seed 42, 10.000 lần. Chạy p966, p967, p968, p969 qua transfer.py và fetch.py, rồi report967.py đến report969.py. T4 trích xuất 127,68 / 105,08 giây, P968 40,09 / 20,11 giây. Mốc so lại trùng AP từng sketch.

## P970 · Vì sao đảo đúng ở đầu bảng không chuyển thành mAP?

Ảnh đúng thứ 1–10 đóng góp +0,0058 / −0,0178 điểm. Sau đó là −0,0237 / +0,6183 điểm và phần do mẫu số là 0 / −0,3830. Các CI cho hai vùng hạng đều chứa 0. Không xác nhận sự đánh đổi sớm và muộn. Ở Ext‑1 tổng đóng góp dương là +0,775 từ 536 lượt, phần âm −0,792 từ 464 lượt. Ext‑2 tương ứng +1,330 và −1,112. Phân rã dùng thứ tự hit, không truy nguyên từng photo. AP khớp P968 trên từng truy vấn, sai số phân rã tối đa 2,37e−7. Thời gian từ cache 43,24 / 20,27 giây, không gồm dựng chỉ mục. [Thiết kế](plan970.md) · [Bảng](effects970.csv). Chạy p970 sau p968, sau đó report970.py.
