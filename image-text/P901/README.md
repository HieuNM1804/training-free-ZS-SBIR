# P901 · Tương tác của hai cạnh CLS có tách ảnh gần hòa?

[Thiết kế](plan.md) · [Kết quả](effects.csv) · [Mã](p901b.py). Mẫu P871 với đủ photo. P901 dừng ở kiểm tra AP. Bản b trả lô photo về 32 và khớp từng AP với P897 ở cả sáu cách đọc sketch, mỗi tập. Dùng log dot thô để ghép các ảnh gần điểm. Bộ ba gồm một ảnh đúng trong 200 hạng đầu và hai ảnh sai gần nhất ở hai phía trong 0,05 log dot. Hậu kiểm theo lớp với 10.000 lượt bootstrap, seed 42.

Với thứ tự theo P376, tương tác J ở ảnh đúng trừ trung bình hai ảnh sai là +0,0158 [−0,0524, +0,0953] / −0,0236 [−0,0540, +0,0090]. Chỉ 234/1.000 và 476/840 sketch có bộ ba. Đổi sang thứ tự DD, hai CI cũng chứa 0. Loại theo tiêu chí về độ phủ và biên. Không suy ra bất biến với mọi phương thức khớp.
