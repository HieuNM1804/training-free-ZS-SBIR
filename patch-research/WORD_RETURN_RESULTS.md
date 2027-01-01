# Từ lặp lại ở ảnh gần nhau vẫn có thể bỏ sót một lớp

[Giao thức 2691275a](WORD_RETURN_PROTOCOL.md) · [Mã 286d2c86](patchstudy/word_return.py) · [Ext-1](patchstudy/word_return_1.json) · [Ext-2](patchstudy/word_return_2.json)

**Dừng lựa chọn theo xác suất lặp lại.** Ở 64 từ, độ lặp lại trừ nền hơn FP 9,24 / 8,55 điểm nhưng kém cách chọn theo xác suất trung bình sau gộp 4,46 / 2,30. Tự đối chiếu cùng ảnh và xáo hàng đều yếu. Trừ phân bố nền giữ nguyên điểm ở mốc đã chốt.

| Cách chọn từ cho photo độc lập | Toàn Ext-1 | Toàn Ext-2 | Chéo Ext-1 | Chéo Ext-2 |
|---|---:|---:|---:|---:|
| FP | 69,16 | 64,69 | 69,20 | 63,31 |
| P376 | 76,44 | 75,32 | 76,47 | 74,68 |
| QG có lân cận ở đích | 84,05 | 77,65 | 84,44 | 77,62 |
| Tự đối chiếu, 64 | 65,51 | 66,59 | 68,26 | 65,00 |
| Xáo cặp, 64 | 54,77 | 57,89 | 59,82 | 56,87 |
| Phổ biến trước gộp, 64 | 75,81 | 69,32 | 75,42 | 72,28 |
| Phổ biến sau gộp, 64 | 82,86 | 75,54 | 83,16 | 75,99 |
| Lặp lại, 64 | 78,40 | 73,24 | 78,62 | 75,38 |
| Lặp lại trừ nền, 64 | 78,40 | 73,24 | 78,62 | 75,38 |
| Lặp lại trừ nền, 32 | 63,09 | 63,49 | 66,46 | 61,41 |
| Lặp lại trừ nền, 128 | 81,90 | 75,97 | 81,64 | 76,11 |
| Lặp lại trừ nền, 256 | 81,23 | 76,91 | 81,34 | 76,45 |
| Phổ biến sau gộp, 256 | 81,75 | 75,73 | 81,98 | 75,98 |

Khoảng 95% cho chênh lệch ở 64 từ so với phổ biến sau gộp trên toàn gallery là −4,46 [−10,71, −0,71] và −2,30 [−8,98, 2,02]. Chia đôi cho −4,54 [−11,15, −0,50] và −0,61 [−3,07, 1,23]. Ở Ext-1 bỏ lần lượt một lớp vẫn kém từ 1,73 đến 4,79 điểm trên toàn gallery. Ở Ext-2 khi bỏ một lớp, chênh nằm trong [−3,02, +0,58]. Với 256 từ, chiều tác động khác nhau giữa hai split. Không chọn ngân sách mới.

Danh sách toàn gallery chứa 10 / 18 từ chưa từng dẫn đầu, so với 5 / 14 của đối chứng phổ biến sau gộp. Dù vậy, nó chỉ chứa từ đóng góp tổng điểm lớn nhất cho 83,15% / 87,65% sketch, thấp hơn 89,81% / 94,49% của đối chứng. Hậu kiểm ở Ext-2 cho AP của door 17,72 so với 80,37. Danh sách lặp lại chứa nhiều biến thể như dolphin và dolphins, renewables và renewableenergy, thiếu cả door và doors. Hai từ sau đều nằm trong danh sách phổ biến. Đây là mô tả một thất bại, chưa chứng minh dạng số nhiều gây ra nó. Ở chế độ chéo, AP của door với phương pháp thử là 83,43.

## Tái lập

Nhánh research/sketch-word-return, [cache và thứ tự chấm](LEXICAL_TRANSFER_RESULTS.md), chạy word_return.py qua training-free.ipynb trên A100-SXM4-40GB. Toàn bộ ma trận ở GPU, 512 sketch độc lập mỗi lô. Chênh AP và khoảng ghép theo lớp như giao thức trước. Chưa hiệu chỉnh nhiều phép thử và chưa đo ngoài Sketchy. Trong JSON, terms64 lưu vị trí trong bảng 32.875 từ của ce_bank. Ánh xạ vị trí sang ID theo thứ tự tăng của các bit bật, rồi giải mã từ vựng BPE CLIP gốc SHA256 924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a. BPE chỉ dùng đọc kết quả. per_class lưu số sketch, AP và chênh với FP, QG, P376, phổ biến sau gộp, tự đối chiếu và chưa trừ nền. coverage là số từ chưa từng dẫn đầu và tỷ lệ giữ được từ đóng góp tổng điểm lớn nhất.
