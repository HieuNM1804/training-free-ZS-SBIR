# Tối ưu được biên giữa các từ, chưa cải thiện được AP

[Thiết kế a7fbd8cf](WORD_WITNESS_PROTOCOL.md) · [Cận đầu](WORD_WITNESS_SCREEN.md) · [Bộ giải a5f6463a](patchstudy/witness_solve.py) · [Cận 1](patchstudy/witness_solve_1.json) · [Cận 2](patchstudy/witness_solve_2.json) · [Chấm e84e4124](patchstudy/witness_eval.py) · [Điểm 1](patchstudy/witness_eval_1.json) · [Điểm 2](patchstudy/witness_eval_2.json)

**Bỏ hướng tối ưu từng nhóm ảnh riêng để chọn từ.** Biên tối ưu thay 19 / 24 trong 64 từ so với biên của nhóm 200 ảnh ban đầu. Khi dùng cùng phép chấm độc lập, chênh AP +0,61 [−0,93, 2,42] và −0,30 [−1,95, 1,24]. So với 64 từ phổ biến sau gộp, chênh −1,14 [−2,53, −0,02] và −0,33 [−1,85, 0,99]. So với FP, +12,57 [8,26, 16,95] và +10,52 [5,84, 15,37]. Việc vượt FP chưa xác định được đóng góp của phép tối ưu.

| Phép chấm | Toàn Ext-1 | Toàn Ext-2 | Chéo Ext-1 | Chéo Ext-2 |
|---|---:|---:|---:|---:|
| FP | 69,16 | 64,69 | 69,20 | 63,31 |
| P376 | 76,44 | 75,32 | 76,47 | 74,68 |
| QG gộp ảnh ở đích | 84,05 | 77,65 | 84,44 | 77,62 |
| Trung bình 200 ảnh mạnh nhất | 77,90 | 74,66 | 78,62 | 74,88 |
| Biên trên 200 ảnh mạnh nhất | 81,11 | 75,51 | 80,35 | 73,64 |
| Tối ưu biên | 81,73 | 75,21 | 80,28 | 75,86 |
| Phổ biến trước gộp | 75,81 | 69,32 | 75,42 | 72,28 |
| Phổ biến sau gộp | 82,86 | 75,54 | 83,16 | 75,99 |

## Kiểm tra khả năng tính đúng

| Phân hoạch | Cận dưới nhỏ nhất trong tập | Cận trên lớn nhất ngoài tập | Số vị trí thay đổi trong tập | Giây giải |
|---|---:|---:|---:|---:|
| Ext-1 toàn bộ | 0.01239943 | 0.01229652 | 19 | 6.19 |
| Ext-1 nửa 1 | 0.00707019 | 0.00703011 | 29 | 5.12 |
| Ext-1 nửa 2 | 0.00617345 | 0.00615298 | 30 | 4.89 |
| Ext-2 toàn bộ | 0.00673078 | 0.00661349 | 24 | 6.17 |
| Ext-2 nửa 1 | 0.00363896 | 0.00360275 | 33 | 6.57 |
| Ext-2 nửa 2 | 0.00321238 | 0.00317242 | 32 | 5.85 |

Bắt đầu từ 512 từ có cận trên cao nhất trong số có thể đổi tập. Mỗi lần mỗi bên phản ứng với trung bình các lựa chọn của bên kia. Tất cả hỗn hợp hợp lệ đều cho cận, không cần giả định hội tụ. Kiểm tra lại cận của toàn bộ 32.875 từ sau mỗi giai đoạn. Với các trường hợp còn chồng lấn, giải LP trên một số đối thủ, dùng nghiệm gốc và đối ngẫu khả thi để tính cận trên toàn bảng, thêm các vi phạm rồi lặp. Khoảng cách dương trong cả sáu lần. Đây là chứng cứ số học float64 trên bảng softmax float32, không phải chứng minh dùng số hữu tỉ hay xác nhận từng vị trí bên trong tập. Thời gian chỉ đo hàm giải sau softmax, không gồm encoder và chấm truy hồi.

## Phân tích

Hai nửa nguồn có 58 / 56 từ chung, so với 44 / 36 khi chỉ dùng biên nhóm ban đầu. Độ ổn định tăng nhưng 64 từ phổ biến sau gộp đã có 60 / 57 từ chung. Ở Ext-1, AP của butterfly, volcano, bell kém đối chứng phổ biến sau gộp 12,97 / 6,65 / 5,82. Ext-2 có tree, cow, wheelchair kém 7,99 / 7,48 / 6,24. Các lớp được chọn hậu kiểm. Chưa có bằng chứng đủ để kết luận hiệu ứng do trùng nghĩa. Không áp dụng thêm quy tắc loại từ theo tay.

## Tái lập

Nhánh research/sketch-word-witness, [cache và cách chấm](LEXICAL_TRANSFER_RESULTS.md), A100-SXM4-40GB qua training-free.ipynb, 10 worker LP HiGHS mỗi worker một luồng, SciPy 1.16.3. Chạy witness_bounds.py, witness_solve.py và witness_eval.py với log cùng tên. Tệp đánh giá kiểm tra SHA256 tệp chọn từ gốc. JSON đăng trên Git đã xuống dòng lại. Mỗi lớp lưu số sketch và AP theo thứ tự tối ưu biên, FP, P376, QG, biên cũ, trung bình k lớn nhất, phổ biến sau và trước gộp. Khoảng ghép theo lớp như giao thức trước, 10.000 lượt seed 42. Chưa chỉnh nhiều phép so. Hai split phát triển, chưa đo TU-Berlin.
