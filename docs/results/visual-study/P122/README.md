# P122 · Những photo sai lặp lại giữa các lớp sketch

**Bác giả thuyết CLS tự đọc giải thích phần lớn hiện tượng.** Chỉ số chuẩn hóa giảm 6,722 khi bỏ self ở block 12. Phần còn lại giảm 4,813. CI95 của chênh lệch hai mức giảm từ −1,044 đến 4,712. [Khóa](plan.md) · [Quyết định](decision.json).

|Cấu hình P109|mAP@all|Lặp chuẩn hóa [CI95]|Lặp tuyệt đối [CI95]|
|---|---:|---:|---:|
|CLIP|30.161|12.984 [10.581, 15.691]|5.749 [4.687, 6.747]|
|FP|69.159|1.449 [1.181, 1.760]|0.127 [0.079, 0.186]|
|AR|48.085|6.262 [5.262, 7.482]|1.501 [0.990, 2.127]|
|FAR|59.186|3.013 [2.513, 3.663]|0.448 [0.271, 0.676]|
|NP|63.739|2.123 [1.740, 2.613]|0.249 [0.158, 0.361]|
|PRE|36.396|14.502 [11.632, 17.846]|5.186 [4.013, 6.394]|
|Qfix|66.870|1.410 [1.147, 1.699]|0.138 [0.086, 0.202]|
|Pfix|66.661|2.196 [1.773, 2.758]|0.229 [0.142, 0.335]|
|BN|63.439|3.606 [2.853, 4.584]|0.462 [0.288, 0.680]|
|BF|68.486|2.194 [1.757, 2.758]|0.209 [0.131, 0.303]|
|XN|55.718|7.126 [5.574, 8.970]|1.375 [0.814, 2.102]|
|XF|64.514|3.946 [3.023, 5.103]|0.508 [0.280, 0.813]|
|FN|52.928|7.472 [5.921, 9.298]|1.588 [1.009, 2.317]|
|FF|62.768|3.927 [3.013, 5.079]|0.547 [0.315, 0.857]|
|HN|51.818|8.112 [6.501, 9.993]|1.795 [1.105, 2.671]|
|HF|61.963|4.567 [3.507, 5.943]|0.659 [0.365, 1.051]|

NP đọc 49 patch bằng query tự nhiên. Qfix đổi riêng query ở sketch, Pfix đổi riêng ở photo. Độ lặp Pfix trừ Qfix bằng 0.786 [0.442, 1.159]. Chênh mAP -0.209 [-1.621, 1.084]. Bootstrap ghép (tệp cục bộ).

Phân tích sau chấm dùng biến thiên toàn phần giữa các phân bố lượt sai trong từng lớp, trung bình đều. Đổi phía photo dịch chuyển 23,59% khối lượng, phía sketch 17,22%. Không diễn giải là tỷ lệ ID đổi hạng. Phân rã (tệp cục bộ).

Đã đối chiếu 16 cấu hình với P109 và kiểm tra W, L của CLIP và FP khớp P121. Trong nhánh `research/visual-recurrence-path`, chạy `study.py`, `asymmetry.py`, `identity.py` từ gốc với dữ liệu lưu. Điều kiện và CI ở kế hoạch.

**Đính chính hậu kiểm.** `identity.py` chia biến thiên toàn phần cho 50 cả khi bỏ một lớp, thay vì 48. Bản tính lại (tệp cục bộ) với `identity_checked.py` dùng hai lần số lớp của từng mẫu. Trung bình và CI95 không đổi. Khoảng bỏ một lớp của Pfix ở lượt sai là 23,23–23,83%. Giữ bản gốc để đối chiếu.
