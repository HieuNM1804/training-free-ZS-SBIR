# P115 · Biên lớn hơn, lỗi mới cũng nhiều hơn

**Loại giải thích ảnh sai khó được ưu tiên quá mức.** Sau khi cắt attention 11 hai phía nhưng vẫn chạy MLP (B00), độ lệch chuẩn cosine tăng trung bình 13,44%. Đối thủ trong các cặp FP sai tăng hơn ảnh sai thông thường 0,01775 [0,00795 · 0,02826] cosine. Sau chuẩn hóa từng hàng, chênh lệch đổi thành −0,10421 [−0,11467 · −0,09304] độ lệch chuẩn, âm ở 25/25 lớp. Đổi tập cặp sang CLIP và Qproj cũng đảo dấu. Không suy ra chỉ do co giãn, vì có hàng tỷ đảo thứ tự. Chưa biết tín hiệu nào mất. Tiếp theo tách phần chọn patch còn nằm trong value ở attention 12.

Mỗi ảnh sai phía trên ảnh đúng hạng r gánh 1/(Rr) của 1−AP, R là số ảnh đúng. Đo trên toàn bộ cặp theo thứ tự KD, cùng trọng số tổn thất từng sketch. ΔAP = lấy lại − mất mới + đổi trọng số cùng sai. Ba cột có đơn vị điểm. Không cộng số cặp để suy ΔAP. Chỉ chuẩn hóa hậu nghiệm. FP là query cố định trên 49 patch, Qproj bỏ phần song song CLS riêng sketch. P00, Q00 cắt riêng photo, sketch.

|So sánh|Lấy lại|Mất mới|Đổi trọng số|Δ AP [CI95]|Sửa / hỏng|Vào / ra 200|
|---|---:|---:|---:|---:|---:|---:|
|FP-CLIP|59.8256|10.6587|-10.1686|38.9983 [34.413 · 43.853]|26624417959 / 3169101312|1405268 / 440719|
|Qproj-FP|4.6579|2.7198|-0.9115|1.0266 [0.452 · 1.668]|1033721784 / 719030345|153069 / 125305|
|P00-FP|8.0556|6.3776|-0.6783|0.9997 [0.099 · 2.001]|1918452033 / 1470705066|431681 / 406520|
|Q00-FP|5.3867|7.7958|1.1302|-1.2789 [-2.509 · -0.217]|1244024679 / 1832643943|249287 / 290116|
|B00-FP|8.8572|9.0481|0.1788|-0.0121 [-1.254 · 1.270]|2192950064 / 2185935952|462103 / 468418|
|P01-FP|6.9081|4.8589|-0.8820|1.1672 [0.557 · 1.792]|1534534859 / 1204372960|298730 / 261513|
|Psham-FP|7.7706|5.7433|-0.8338|1.1936 [0.480 · 1.924]|1844107614 / 1329101449|395032 / 364020|

## Kiểm tra độ nhạy

Cùng Δ B00 trừ FP, lấy tập cặp do CLIP gốc chọn cho chênh ảnh sai khó +0,00691 [0,00294 · 0,01132] thô và −0,03610 [−0,04636 · −0,02616] chuẩn hóa. Đổi sang Qproj được +0,01790 [0,00814 · 0,02833] và −0,10381 [−0,11407 · −0,09276]. Mỗi phép đo lấy chênh thay đổi điểm ảnh sai của cặp so với trung bình thay đổi điểm ảnh sai của chính truy vấn. Các tập cặp phụ thuộc nhau. Không dùng thống kê điểm để suy luận. [Kế hoạch](plan.md) · Bổ sung trước đọc kết quả (tệp cục bộ) · Kết quả (tệp cục bộ).

## Tái lập

Nhánh `research/visual-rank-loss` tại `ce945f42`, mã trong `experiments/visual_rank_loss`. Chạy `test_account.py`, `test_totals.py`, `launch.py --start` ở phiên Kaggle offline mới, `pull.py --watch`, `finish.py`, `anchors.py`. Dùng thư mục đầu ra mới khi chạy lại, giữ bản khóa (tệp cục bộ). Đối chiếu hai bản đầy đủ (tệp cục bộ), [kiểm tra giao thức](validation.json), [điểm](metrics.csv), [ghép lớp](paired.json), sổ lỗi (tệp cục bộ), độ rộng (tệp cục bộ). Khớp từng truy vấn P114. Hoán vị gallery gây chênh hai vị trí trong 200 của B00 do hòa, không đổi thành viên. Không đạt bất biến hạng tuyệt đối. Mỗi T4 chạy khoảng 24 phút, trung vị khoảng 22 ms cho một truy vấn của toàn bộ 16 cách đọc cùng lúc, chưa đo chi phí độc lập. Chỉ Ext-1, không mở tập khác.
