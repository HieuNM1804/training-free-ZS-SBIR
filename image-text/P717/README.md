# P717–719 · Mô tả riêng cho 601 tên Open Images

[Thiết kế trước khi chấm](plan.md) · [Bảng đủ](scores.csv) · [Đối chiếu](comparisons.csv) · [Mã tạo câu](build.py) · [Cụm mô tả](cues.txt).

## P717

Tôi soạn một cụm tiếng Anh cho từng tên trong danh sách công khai, trước khi chấm, chủ yếu nêu bộ phận và hình dạng điển hình. Một số cụm chứa màu hoặc chất liệu. Không dùng tên lớp benchmark để thêm từ. Dùng nguyên chuỗi tên, kể cả khi mạo từ hoặc số ít không tự nhiên. Mỗi phía chỉ có một câu. Ví dụ `a drawing of a dog with a protruding muzzle, four paws and a tail.` So với `a drawing of a dog.`. Photo dùng `a photo of the dog.` và cùng cụm bổ sung. Đây là phép thử có thông tin do trợ lý soạn, tách khỏi mục tiêu chính. DCLIP cũ ở commit `6a603c3` chỉ phủ 179 tên, trung bình nhiều câu, có lật sketch, nên điểm cũ không so trực tiếp. [Tiền lệ DCLIP](https://openreview.net/forum?id=jlAjNL8z5cs).

Kaggle offline, CLIP B/32 đóng băng. Cache P630, 40 sketch/lớp, 1.000 và 840 truy vấn, đủ 17.100 và 12.552 photo, giữ bản trùng. KD-SBIR Ext-1 @all và Ext-2 @200. B1 dùng CLS, dựng lại hình học text, k=601, β=30. Dot dùng query tự nhiên trên 49 patch cho sketch, DD cho photo, softmax β=90 rồi dot qua 601 tên. P376 gốc có 32.875 token dùng câu drawing chung. Không trộn từ điển. Không dùng ảnh tham chiếu. Không chọn cấu hình theo điểm.

|Câu bổ sung|Dot Ext‑1|Dot Ext‑2|B1 Ext‑1|B1 Ext‑2|
|---|---:|---:|---:|---:|
|Không có|73,916|69,120|68,633|69,849|
|Chỉ sketch|71,550|66,805|66,473|69,689|
|Chỉ photo|73,645|68,048|69,406|69,870|
|Cả hai|72,841|65,955|66,998|68,504|
|Cả hai, câu chung|73,377|68,835|68,509|68,499|
|Cả hai, tráo cụm|65,086|61,791|65,970|68,926|

So với câu ngắn, dot hai bên đổi −1,074 [−4,056, +1,971] và −3,165 [−8,219, +1,731]. Trung bình mất 4,18 và 6,08 photo đúng trong top 200. So với tráo cụm, gain +7,755 và +4,164. 599/601 cụm tráo giữ độ dài BPE. Nội dung có ảnh hưởng nhưng không đạt tiêu chí. Khi cố định cùng prompt drawing hai miền để giống P376, cặp ngắn → dài trên 601 tên cho 74,117 → 71,744 và 69,113 → 66,091. Bảng scores dùng 0…5 tương ứng drawing a/the/trống, sketch a/the/trống, 6 là photo the.

## P718–719 · Phản ứng theo tên

Trên 18 và 14 lớp khớp nguyên văn, tỷ lệ sketch chọn đúng top 1 đổi 54,58 → 49,44% và 42,32 → 39,11%. So với trung bình 600 tên khác, logit đúng tăng 1,819 và 1,815 còn đối thủ mạnh nhất tăng 2,235 và 2,347. Sau khi mất top 1, 15/21 trường hợp horse chuyển sang mule và 10/10 sword chuyển sang dagger. Đây là chẩn đoán hậu kiểm. [Thứ hạng](names718.csv) · [Biên](margin719.csv) · [Đối thủ](rivals719.csv) · [Thử sửa riêng từng tên](../P720/README.md).
