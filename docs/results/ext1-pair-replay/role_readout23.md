# MLP cuối có thể làm giảm độ chính xác của tên lớp và cải thiện truy hồi

Ext‑1 phát triển trên `research/adjacent-attention-order` tại `4922e206`. 14.179 sketch, 17.100 photo kể cả trùng. Giữ sketch ở đầu ra, đổi photo từ trước sang sau MLP cuối. CLIP ViT-B/32. Tách riêng 601 tên và 32.875 từ. Khoảng 95% bootstrap ghép theo lớp 5.000 lần seed 42, gallery cố định.

| Đầu đọc | Trước | Sau | Chênh mAP |
|---|---:|---:|---:|
| B1 |69,223|68,803|−0,420|
| B1 sketch, W₀ photo |71,485|71,810|+0,325|
| W₀ |74,473|74,587|+0,115|
| Z |72,164|75,101|+2,937|

Trên 23 lớp có tên trong Z, tỷ lệ photo gọi đúng tên giảm 6,72 điểm. Cân theo số sketch mỗi lớp giảm 6,23 [−12,38, −1,24]. Trên cùng 23 lớp mAP tăng 2,78 [0,69, 4,90], xác suất ảnh nguồn thắng ảnh khác cùng lớp thay đổi −0,05 [−1,57, 1,47]. Có 11 lớp đồng thời giảm độ chính xác tên và tăng AP. [Chọn theo hạng](role_selecttime.txt) có thể đảo dấu kết luận nên dùng [mẫu cố định](role_fixedrank.txt) và [truy hồi](role_rankmap.txt).

[Tách tên lớp](role_termshift.txt) · [Đầu đọc](role_termreader.txt) · [Hoán đổi hạng](role_readpath.txt) · [Entropy](role_readentropy.txt) · [Hoán đổi hệ số](role_entdonor.txt)

## Vì sao độ chính xác tên và truy hồi khác nhau?

Trong phép tách ảnh theo thứ tự tên rồi phân rã dãy giá trị theo entropy và hình dạng còn lại, Z có +0,656 [−0,163, 1,549] từ thứ tự, +1,884 [0,709, 3,123] từ entropy và +0,397 [−0,031, 0,858] từ hình dạng. Tổng từng truy vấn khớp thay đổi AP. Đây là một cách phân bổ tương tác, không phải cách duy nhất. Mức tăng 2,937 đã nằm trong Z gốc.

Trên photo trước MLP, khớp entropy sau MLP riêng từng ảnh được 74,397, so với 72,538 khi thay bằng hệ số trung bình nhân, 71,419 khi hoán vị và 73,443 khi đổi giữa các ảnh gần nhau theo entropy đầu. Ba cách đối chứng dùng gallery chỉ để phân tích. Hiệu so với đổi giữa ảnh gần là +0,954 [0,050, 1,873]. Chưa có kết luận cho mọi hàm của entropy hoặc mọi nhiệt độ cố định.

[Đổi riêng chuẩn](role_readnorm.txt) của vector chiếu đã nhân lại độ lệch chuẩn đầu vào LayerNorm cho −0,064 [−0,399, 0,247] ở Z. Phần tử số cho +3,001 [0,828, 5,168]. Thay hướng vector cũng thay khoảng cách giữa các logit và entropy, dù giữ chuẩn. Hai phân rã đo hai can thiệp khác nhau. Tương quan giữa log tỷ lệ chuẩn và log hệ số khớp entropy chỉ −0,070. Lượt đầu lỗi do trùng biến, đã sửa, hai đầu mút khớp mọi AP và P@100. [MVP đã loại](role_localiso.md) chỉ tăng 0,061 điểm Z. Chưa dùng Ext‑2 hoặc TU để chọn phương pháp.

## Kiểm tra nguyên nhân của mốc 76,125

Ext‑1 · `research/adjacent-attention-order` · nền `4922e206` · W₀ T4 0, Z T4 1. Cùng sketch cuối và gallery. Với x và y là logit photo trước và sau MLP, c là hiệp phương sai trên các tọa độ của x và y−x chia phương sai x. [Phép phân rã](role_entwrite.txt) cho c có trọng số softmax không giải thích phần lớn thay đổi AP. Đối chứng trọng số đều y−cx đạt 76,125 ở Z, +1,024 [0,315, 1,757] trên 16/25 lớp tăng. Thấp hơn ngưỡng +1,5. Mọi c của Z đều âm, trung bình −0,334. Vì vậy biểu thức có tác dụng cộng một phần logit cũ.

[Khớp entropy](role_entangle.txt) giữ lại +0,473 [0,179, 0,793] trên Z khi giữ entropy gốc. Chuẩn hóa lại vector ảnh cho +0,133 [−0,335, 0,613]. [Đổi hệ số](role_entfixed.txt) cho 76,196 nếu thay bằng trung bình gallery và 76,109 khi hoán vị hệ số seed 42. Hiệu riêng trừ chung −0,071 [−0,199, 0,051], riêng trừ hoán vị +0,016 [−0,115, 0,147]. Hai hàng dùng gallery chỉ để chẩn đoán. Chưa có bằng chứng lợi ích do ghép hệ số với từng ảnh. Loại hướng này. Không dùng số trên làm điểm đánh giá độc lập. Lần chạy đầu lỗi trùng biến, Z từng hết bộ nhớ trong phép khớp entropy. Đã chạy lại thành công và kiểm chứng hai đầu trên mỗi truy vấn.
