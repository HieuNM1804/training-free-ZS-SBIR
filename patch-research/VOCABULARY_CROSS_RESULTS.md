# Phần bị bỏ của từ điển CLIP giải thích phần lớn chênh lệch khi chuyển sang THINGS

[Giao thức 70b86a03](VOCABULARY_CROSS_PROTOCOL.md) · [Ranh giới từ 7ce02125](patchstudy/things_split.py) · [Mã e6174dfa](patchstudy/vocabulary_cross.py) · [Ext-1](patchstudy/vocabulary_cross_1.json) · [Ext-2](patchstudy/vocabulary_cross_2.json)

**Loại mở rộng trực tiếp bằng toàn bộ tên mới.** Khi giữ tất cả token P376, thêm 1.985 chuỗi chênh +0,19 [−0,31, +0,77] / −0,41 [−1,38, +0,42] điểm mAP. Bỏ lần lượt từng lớp khi lấy trung bình, chênh Ext-2 vẫn âm, từ −0,63 tới −0,05. Giữ đủ ảnh để chấm trước khi tính các hiệu ứng. CI 95% ghép lớp 10.000 lần seed 42.

| Tập từ | Ext-1 mAP / P@100 / trắng / hạng đầu | Ext-2 mAP / P@200 / trắng / hạng đầu |
|---|---|---|
| FP | 69,16 / 76,85 / 3,51 / 38,05 | 64,69 / 61,53 / 2,60 / 21,01 |
| P376, C+A | 76,44 / 82,22 / 7,03 / 74,09 | 75,32 / 73,29 / 5,29 / 38,08 |
| C, 1.363 token chung | 78,02 / 79,99 / 7,82 / 79,70 | 71,24 / 69,93 / 6,23 / 49,49 |
| 1.363 token ngẫu nhiên | 53,44 / 57,56 / 10,33 / 89,73 | 57,05 / 53,34 / 6,69 / 48,95 |
| THINGS, C+B | 78,28 / 80,96 / 7,00 / 64,65 | 71,62 / 70,42 / 5,55 / 43,05 |
| Hợp, C+A+B | 76,64 / 82,06 / 6,84 / 70,75 | 74,92 / 72,88 / 5,08 / 36,49 |
| P376 thêm 956 cụm | 76,79 / 82,38 / 7,02 / 72,08 | 75,26 / 73,28 / 4,99 / 36,27 |
| P376 thêm 1.029 chuỗi khác | 76,28 / 81,80 / 7,10 / 73,20 | 74,77 / 72,61 / 5,48 / 38,88 |
| Chỉ thêm B ở tử số | 75,73 / 81,16 / 7,36 / 76,77 | 73,54 / 71,59 / 5,75 / 40,28 |
| Chỉ thêm B ở mẫu số photo | 76,59 / 82,27 / 6,83 / 69,00 | 75,36 / 73,42 / 5,04 / 36,80 |

Trung bình hai thứ tự đổi từ P376 sang THINGS, bỏ 31.512 token A đóng góp +1,61 [−1,56, +4,08] / −3,69 [−7,65, +0,45]. Thêm B đóng góp +0,23 [−0,70, +1,44] / −0,01 [−1,12, +1,17]. Đây là phân bổ điểm trên hai split phát triển với bất định đáng kể. Tên mới gồm 963 tên một từ phải tách thành nhiều token, 956 cụm, 66 tên có dấu câu. Không chuỗi nào của B là một token đơn.

## Vì sao giữ 1.363 tên chưa đủ?

So với P376, chỉ giữ C cải thiện 22/25 lớp trên Ext-1 và 8/21 lớp trên Ext-2. Cùng một lớp windmill giảm 37,8 / 27,2 điểm, song song với mức tăng 16,6 cho harp ở Ext-1 và 26,6 cho songbird ở Ext-2. Những con số theo lớp dùng để chẩn đoán sau chấm. Chưa xác định việc xóa chính tên vật thể hay xóa những từ khác đóng vai trò lớn hơn. Không bổ sung tên đích bằng tay.

Tái lập từ [mã ID THINGS](LEXICAL_VARIANTS_RESULTS.md), ghi stdout của things_split.py ở dạng byte vào things_split.json với SHA-256 9a2bc9c1f3a25867739b9e547ed3e2d5b2b56f0860f7b67125a83042d2f780e8, chạy vocabulary_cross.py qua training-free.ipynb trên A100. Mọi token chung dùng embedding lưu sẵn của P376. Điểm trên hợp khớp với tính softmax trực tiếp trong sai số 3e−16, kiểm tra thêm, đảo và lặp ảnh và truy vấn ở mức embedding dưới 2e−15. Không dùng TU-Berlin.
