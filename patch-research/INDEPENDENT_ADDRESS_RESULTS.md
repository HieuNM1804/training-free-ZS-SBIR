# Bỏ tìm hàng xóm cho từng photo mới

[Giao thức 447f4c69](INDEPENDENT_ADDRESS_PROTOCOL.md) · [Mã e089960e](patchstudy/independent_ties.py) · [Ext-1](patchstudy/independent_ties_1.json) · [Ext-2](patchstudy/independent_ties_2.json)

**Có thể bỏ cả hai đồ thị và chỉ giữ hai ID.** Chọn từ theo trung bình xác suất trên từng photo gốc rồi lập bảng, không dùng ảnh lân cận, đạt 79,94 / 75,64 trên toàn gallery và 79,51 / 75,44 ở hai nửa chéo. Phương pháp chính chọn từ sau gộp ở nguồn rồi triển khai trên ảnh mới đạt 80,27 / 75,25 và 79,48 / 75,30. Hai lựa chọn không tách được qua khoảng ghép theo lớp. Khi loại hẳn đồ thị, không cần tìm ảnh gần nhau ngay cả lúc lập chỉ mục.

| Quy tắc | Toàn Ext-1 | Toàn Ext-2 | Chéo Ext-1 | Chéo Ext-2 |
|---|---:|---:|---:|---:|
| FP | 69,16 | 64,69 | 69,20 | 63,31 |
| P376 | 76,44 | 75,32 | 76,47 | 74,68 |
| QG có lân cận ở đích | 84,05 | 77,65 | 84,44 | 77,62 |
| 256 tọa độ ở hai phía | 81,75 | 75,73 | 81,98 | 75,98 |
| Một ID sketch | 79,40 | 75,57 | 79,58 | 75,08 |
| Một ID photo | 80,97 | 75,37 | 80,65 | 75,94 |
| Hai ID, từ mạnh nhất của sketch | 77,01 | 69,82 | 76,16 | 70,56 |
| Hai ID, chỉ đường chéo | 79,50 | 74,88 | 78,87 | 75,34 |
| Hai ID, tương quan trên nguồn | 80,27 | 75,25 | 79,48 | 75,30 |
| Hai ID, tương quan QG nguồn | 81,22 | 76,14 | 80,36 | 75,07 |
| Hai ID, bỏ mọi đồ thị | 79,94 | 75,64 | 79,51 | 75,44 |

Bản chính so với FP +11,11 [7,38, 14,99] và +10,56 [5,86, 15,38]. Trên nửa đích riêng +10,28 [6,56, 14,11] và +11,99 [7,59, 16,45]. Chênh lệch giữa bản chính và bỏ đồ thị nguồn +0,32 [−0,12, 0,76] và −0,39 [−2,08, 0,94]. Chỉ lấy đường chéo giảm 0,76 / 0,38 và cả hai khoảng chứa 0. Chưa đủ bằng chứng cho tương quan chéo.

Trên photo độc lập, 255 / 246 từ từng đứng đầu trong danh mục 256 từ của bản chính. Trước khi gộp chọn từ, con số tương ứng là 250 / 236. Số địa chỉ cần tách thêm rất nhỏ so với 91 / 56 từ của [phương pháp có gộp ở đích](TIED_ADDRESS_RESULTS.md). Với bản bỏ đồ thị, khi đổi vai hai nửa, 3 và 3 photo Ext-1, 27 và 22 photo Ext-2 có từ dẫn đầu chưa từng thắng ở nguồn. Các ảnh này dùng từ mạnh nhất trong những từ có nhóm. Tất cả photo đích đều được chấm.

## Kiểm tra và tái lập

Nhánh research/sketch-independent-address. [Cache và cách đo](LEXICAL_TRANSFER_RESULTS.md), chạy independent_ties.py qua training-free.ipynb trên A100-SXM4-40GB. Mã 77eb5fca phát hiện một ảnh ở biên chia trung vị không tái tạo đúng nhóm ở nửa Ext-2. Bản e089960e xác minh điểm bằng ngưỡng, gộp các điểm bằng nhau ở biên vào cùng nhóm phía trên và tính lại trung bình nhóm nguồn. Hai lần dựng bảng ở nửa có 6.276 ảnh báo một trường hợp mỗi lần. Đều giữ đủ 256 địa chỉ nguồn. Ext-1 lặp lại cùng SHA256 bản đầu. Các dòng nhóm dùng năm thứ tự hòa 42–46. Bootstrap ghép theo lớp seed 42, 10.000 lượt trên trung bình mỗi sketch, chưa tính nhiều phép so. by_class có số sketch và AP bản chính, FP, QG, P376, một ID sketch, một ID photo, đủ 256, đường chéo, từ mạnh nhất, không đồ thị. Tập nguồn và đích chéo cùng phân bố lớp. Không dùng TU-Berlin.
