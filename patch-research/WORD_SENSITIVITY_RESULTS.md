# Phương sai qua đầu chiếu ảnh không dự báo đúng từ gây nhầm

[Giao thức 40f10753](WORD_SENSITIVITY_PROTOCOL.md) · [Mã dea78b3b](patchstudy/word_sensitivity.py) · [Ext-1](patchstudy/word_sensitivity_1.json) · [Ext-2](patchstudy/word_sensitivity_2.json)

**Bác dự đoán về phương sai thấp.** 82,42% và 81,50% trong tám biên chuyển đúng/sai đầu tiên có từ trội khác nhau. Lấy các biên thuộc nhóm này có chênh log điểm tối đa 0,01, còn 66.254 / 51.716 lượt. Cả hai thứ tự đúng trước và đúng sau được tính trọng số bằng nhau. CI 95% ghép lớp 10.000 lần, seed 42.

| Chọn ảnh có giá trị thấp hơn | Ext-1, % đúng | Ext-2, % đúng |
|---|---:|---:|
| Phương sai | 43,67 [36,37, 50,93] | 47,10 [37,08, 57,57] |
| Chuẩn bình phương của từ trừ tâm | 43,39 [36,09, 50,55] | 46,74 [36,80, 57,22] |
| Phương sai sau chuẩn hóa hướng từ | 57,01 [49,76, 64,54] | 53,42 [43,25, 62,91] |
| Phương sai sau xoay ngẫu nhiên | 43,74 [36,58, 50,76] | 46,85 [36,92, 57,30] |
| Trung bình do beta | 59,78 [54,38, 65,16] | 54,24 [45,39, 62,92] |
| Trung bình cộng nửa phương sai | 59,57 [54,10, 65,11] | 54,49 [45,91, 62,90] |
| Hoán vị phương sai theo ID | 49,44 [41,85, 56,81] | 44,22 [38,10, 50,51] |

Phương sai hơn xoay −0,07 [−0,68, +0,54] / +0,26 [−0,75, +1,43] điểm phần trăm. Lấy trung bình riêng từng sketch cho mỗi thứ tự, tỷ lệ đúng 44,38 / 46,65%. Ở các biên sát hạng 200, tỷ lệ đúng 43,08 / 45,41%. Cả ba phép kiểm tra đều không ủng hộ giả thuyết. Hiệu ứng beta đáng chú ý trên Ext-1 nhưng CI Ext-2 chứa 50%. Chưa có căn cứ đổi dấu hoặc sửa bias.

## Giới hạn của một trọng số cố định theo từ

Với các biên đầu sát điểm, từ *bird* (3329) xuất hiện ở 1.289 phía sai và 1.234 phía đúng trên Ext-2. Từ *scissors* (30867) có 1.011 phía sai và 2.371 phía đúng. Trên Ext-1, *fowl* (31685) có 2.854 phía sai và 420 phía đúng. Một truy vấn có thể được tính nhiều lần. Đây là tần suất có điều kiện trên các biên, chưa thấy quan hệ nhân quả. Bảng ID lấy từ JSON, giải mã bằng phép nối hai phần tử dòng merge đánh số ID trừ 512 trong BPE của OpenAI CLIP (SHA-256 924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a).

Tái lập bằng training-free.ipynb, A100, các cache [đã xác minh](DIRECT_GAP_RESULTS.md). So hai công thức phương sai cho sai lệch dưới 3e−15. Đối chứng giữ nguyên P376 với mAP 76,44 / 75,32, P@K 82,22 / 73,29, tỷ lệ trắng top 200 là 7,03 / 5,29%, hạng đúng đầu 74,09 / 38,08. Đây là phép đo sau chấm. Mọi nhãn và cặp kề hạng chỉ dùng trong phần đánh giá. Không có điểm retrieval mới.
