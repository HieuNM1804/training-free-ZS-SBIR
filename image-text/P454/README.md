# P454 · Hai chức năng của đường CLS tới patch

Giữ nguyên DD cho photo và dot. Mẫu P350 đủ gallery, 40 sketch/lớp, n=1.000 và 840. CI 95% bootstrap ghép lớp 10.000 lượt seed 42. Mỗi patch có attention b + M − gM + gC với g là xác suất đọc CLS, M là value kỳ vọng có điều kiện trên patch, C là value CLS, cả hai trừ bias b.

|Block 1–11|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Bỏ cả hai hạng phụ thuộc g|27,129|30,420|
|Chỉ giữ −gM|54,126|51,945|
|Chỉ giữ gC|53,067|55,201|
|Cả hai hạng, g trung bình trong từng head|66,157|63,093|
|DD tính lại trừ g trung bình|+10,266 [7,108, 13,743]|+11,415 [7,824, 14,992]|

Tác dụng trung bình qua hai thứ tự của −gM là +25,176 / +20,416 và của gC là +24,118 / +23,672 tính từ điều kiện bỏ cả hai. Chênh +1,059 [−4,005, 6,010] / −3,256 [−10,175, 3,264]. Tương tác −3,641 [−9,827, 2,769] / −2,218 [−8,475, 3,613]. Không đủ bằng chứng một hạng lớn hơn. Không đạt ngưỡng phương pháp. Làm đều vừa mất liên hệ theo vị trí vừa mất phân tán, cần phân biệt hai tác động. Kết quả cũng phụ thuộc cách tách bias.

Sai số tái lập đầu ra head tối đa 4,53e-6. Điều kiện cắt khớp từng AP P453. Chạy start454.py relay454a, measure.py, effects.py sau P453. [Kế hoạch](plan.md) · [Điểm](scores.csv) · [Tác dụng](effects.csv).

## Khả năng chọn cách đọc từ attention

Chẩn đoán thêm, có đáp án, trên mẫu P350. Khi chọn riêng từng sketch giữa DD và sáu can thiệp P453–454, trung bình AP lớn nhất đạt 82,58 / 85,17. So với DD là +6,16 [4,73, 7,75] / +10,67 [8,19, 13,22]. Đây là mức tăng nếu biết cả AP từng phương án. CI ghép lớp phản ánh biến thiên của đại lượng này trên mẫu.

Khi chỉ được cắt ở một ngưỡng của độ phân tán g, dù chọn ngưỡng và hai đầu đọc bằng đáp án riêng mỗi split, tối đa 76,4245 / 74,8111. Cho phép bốn khoảng liên tiếp đạt 76,6514 / 75,0751. Với trung bình g thay độ phân tán, bốn khoảng đạt 76,6827 / 75,2758. Chỉ bác bỏ họ quy tắc trên mẫu này. Tính bằng quy hoạch động không chia các giá trị bằng nhau, so với vét cạn trên 30 bộ số nhỏ. [Quy trình](selection-plan.md) · [Số liệu](selection.csv) · [Mã](selection.py).

## Chuyển lựa chọn giữa các bản vẽ cùng nguồn

Hậu kiểm có nhãn trên 138 / 112 nguồn có ít nhất hai sketch trong mẫu (291 / 237 bản vẽ). Mỗi ảnh nguồn một phiếu. Tính kỳ vọng trên mọi cặp khác sketch cùng nguồn, chia đều khi hòa AP. Chọn riêng bằng đáp án cho từng sketch cho +6,15 / +10,08. Chọn bằng đáp án một cách đọc tối đa hóa AP trung bình của cả nhóm cùng nguồn cho +4,34 / +7,87. Cả hai đều dùng AP của chính sketch đích.

Khi lấy lựa chọn tối ưu của bản vẽ khác cùng ảnh nguồn để chấm sketch đích, chênh với DD là −4,46 [−6,72, −2,21] / −3,17 [−6,13, −0,59]. So với lấy từ bản vẽ khác nguồn cùng lớp, chênh +0,42 [−1,70, 2,34] / +2,09 [−1,48, 5,43]. Chưa thấy bằng chứng nguồn chung cho phép dự báo một cách ổn định. Không suy ra mọi lựa chọn theo ảnh đều bất khả thi. Đã tính lại trực tiếp từng cặp, trùng đến 1e-9. [Số liệu](transfer.csv) · [Mã](transfer.py).
