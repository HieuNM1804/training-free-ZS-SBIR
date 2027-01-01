# Ghép đồng nghĩa thắng ghép sai nhưng không vượt chấm từng cách gọi riêng lẻ

[Giao thức d256060d](LEXICAL_VARIANTS_PROTOCOL.md) · [Tạo ID bbba78cf](patchstudy/things_ids.py) · [Đo bb75f19a](patchstudy/lexical_variants.py) · [Ext-1](patchstudy/lexical_variants_1.json) · [Ext-2](patchstudy/lexical_variants_2.json)

**Dừng cách ghép đồng nghĩa này.** So với giữ 3.348 chuỗi riêng biệt, chênh −0,14 [−1,67, +1,19] / −1,06 [−2,84, +0,80]. So với tráo tên phụ, chênh +1,90 [0,57, 3,25] / +2,70 [0,91, 4,43]. Ghép sai có thể gây hại cho cả những khái niệm vốn dễ. Đối chứng tráo đơn độc chưa chứng minh cần gộp xác suất.

| Phương án | Ext-1 mAP / P@100 / trắng / hạng đầu | Ext-2 mAP / P@200 / trắng / hạng đầu |
|---|---|---|
| FP | 69,16 / 76,85 / 3,51 / 38,05 | 64,69 / 61,53 / 2,60 / 21,01 |
| P376 | 76,44 / 82,22 / 7,03 / 74,09 | 75,32 / 73,29 / 5,29 / 38,08 |
| 1.854 tên chính | 76,96 / 78,67 / 7,24 / 69,63 | 70,30 / 68,91 / 6,04 / 48,12 |
| 1.823 tên chính duy nhất | 76,99 / 78,72 / 7,20 / 68,76 | 70,33 / 68,94 / 6,02 / 48,16 |
| 3.348 chuỗi duy nhất | 78,28 / 80,96 / 7,00 / 64,65 | 71,62 / 70,42 / 5,55 / 43,05 |
| 3.531 tọa độ theo dòng và cách viết | 78,32 / 80,89 / 7,16 / 66,10 | 71,56 / 70,36 / 5,52 / 42,49 |
| Chỉ cùng cách viết, xác suất theo dòng | 78,16 / 80,23 / 7,57 / 69,44 | 69,85 / 68,25 / 6,33 / 48,34 |
| Cùng cách viết nhân số tên trong dòng | 78,49 / 80,68 / 7,09 / 67,77 | 71,52 / 70,22 / 5,51 / 44,19 |
| Tráo tên phụ | 76,23 / 78,80 / 8,04 / 73,99 | 67,87 / 66,01 / 7,02 / 54,34 |
| Ghép tên cùng dòng | 78,14 / 80,18 / 7,54 / 72,14 | 70,57 / 69,00 / 6,14 / 50,53 |

So FP, ghép cùng dòng tăng 8,98 [4,79, 12,92] / 5,88 [0,58, 11,23] điểm. So P376, chênh +1,69 [−1,78, 4,54] / −4,76 [−9,38, −0,20]. Hiệu dương ở 20/25 và 6/21 lớp. Bỏ lần lượt từng lớp, hiệu so P376 nằm trong [1,08, 2,73] và [−6,02, −3,38]. Các khoảng bỏ một lớp là cực trị, còn CI 95% lấy bootstrap ghép theo lớp 10.000 lần seed 42. Cả hai split đã dùng phát triển. Hạng đúng đầu tiên tính từ 1, trắng đo trong top 200.

## Khác cách gọi

Tỷ phần khớp khác cách gọi trong cùng một dòng là 18,31% / 22,91% trung bình trên top 200. Tại tối đa tám biên đúng–sai đầu có chênh log điểm ≤0,01, ảnh đúng có tỷ phần này lớn hơn với tần suất cân bằng hai hướng 48,98% [43,20, 54,93] / 54,77% [45,23, 62,82]. Chưa xác nhận đây là nguồn sửa lỗi. Ghép theo dòng giữ 30/217 và 18/161 lượt vượt mốc ở [nhóm A](CONFLICT_BOUNDS_RESULTS.md), 35/51 và 32/91 ở nhóm B.

## Tái lập

Dùng [metadata THINGS](https://osf.io/download/um6a9/) theo [Hebart và cộng sự](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0223792). Chỉ đọc hai cột tên. Môi trường có gói clip của OpenAI chạy things_ids.py, chuyển stdout nhị phân trực tiếp vào tệp things_ids.json trong thư mục chạy trên A100. SHA-256 e1ffd9b63eb98a863e5a3c06fced2bad320a56208d6a55cbab9f8768d9b39009. Gọi lexical_variants.py qua training-free.ipynb sau [các cache P376](DIRECT_GAP_RESULTS.md). 912 dòng có nhiều tên, tối đa 11 cách gọi. Bỏ 10 trường tên phụ không qua bộ lọc ký tự. Có 1.363 chuỗi trong từ điển P376, sai số cực đại mã hóa lại dưới 3e−7. Thay, thêm và lặp ảnh và truy vấn ở mức embedding làm đổi điểm dưới 5e−15. Không lưu ảnh hoặc tên lấy từ benchmark vào từ điển.

Nhãn dùng khi tính chỉ số. Giữ cố định Q, B, hệ số 90 và mẫu câu drawing. Chênh giữa hai từ điển còn lẫn việc thêm tên ghép và bỏ từ cũ. Không đánh giá TU-Berlin.
