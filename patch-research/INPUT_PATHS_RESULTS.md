# CLS và những patch khác cung cấp tín hiệu gì cho một ô trắng?

[Giao thức đã chốt](INPUT_PATHS_PROTOCOL.md) · [Phân rã lỗi chọn](INPUT_PATHS_REGRET.md) · [Kiểm tra sai lệch chọn mẫu](INPUT_PATHS_BIAS.md) · [Mã, tệp kết quả và cách tái lập](INPUT_PATHS_REPLAY.md)

**Dừng bộ chọn dựa vào số photo được hai nguồn cùng đưa lên đầu danh sách.** Phương pháp này đạt 16,27 mAP@all ở Sketchy Ext-1 và 13,63 mAP@200 ở Ext-2, thấp hơn cả kỳ vọng chọn đều. Phép can thiệp lại cung cấp dữ liệu để đánh giá một giả thuyết cụ thể về vai trò của CLS.

## Vì sao cần tách nguồn?

[Đợt trước](INK_ORDER_RESULTS.md) ghi nhận một số ô trắng thắng mọi ô có nét ngay cả khi chọn bằng nhãn ở một nửa gallery và kiểm tra trên nửa kia. Có hai cách giải thích. Ô trắng có thể phản ánh tín hiệu toàn ảnh từ CLS, hoặc nhận tín hiệu từ những vị trí khác. Cũng có thể dự đoán đến từ vị trí đó trên lưới bất kể nội dung. Quy tắc chỉ nhìn độ thay đổi khi xáo pixel không phân biệt được những khả năng này.

Giữ OpenAI CLIP ViT-B/32 đóng băng. Một sketch RGB tạo ra lưới 7 × 7. Mỗi patch trắng có đủ 1.024 pixel RGB bằng 255 ở cả ba kênh sau resize. Photo luôn dùng một vector FP toàn ảnh. Mỗi vị trí trên sketch cho một vector 512 chiều, đọc bằng phép chiếu value của FP sau 11 block. Một vector dùng để xếp hạng mọi photo theo cosine.

Tại mỗi block từ 1 đến 11, tính lại riêng từng dòng attention của patch nhận. Query, đường tự chú ý, residual và MLP của vị trí nhận được tính từ chính trạng thái hiện tại. Các nguồn bên ngoài cấp key và value từ lượt chạy sketch nguyên vẹn hoặc từ lượt chạy ảnh trắng. Ảnh trắng cố định có cùng kích thước và bảng vị trí. Dùng đủ 50 token trong softmax cho cả bốn điều kiện.

| Ký hiệu | CLS ngoài vị trí nhận | 48 patch khác | Cách đọc |
|---|---|---|---|
| B | Ảnh trắng | Ảnh trắng | Mốc giữ ô đầu vào, vị trí và quá trình tự cập nhật |
| C | Sketch | Ảnh trắng | Chỉ CLS cấp tín hiệu bên ngoài từ sketch |
| P | Ảnh trắng | Sketch | Chỉ các patch khác cấp tín hiệu bên ngoài từ sketch |
| F | Sketch | Sketch | Khôi phục đầu ra gốc |

Thay đổi C − B đo tác dụng của CLS khi 48 patch khác ở trạng thái ảnh trắng. F − P đo tác dụng của CLS khi nhận tín hiệu các patch từ sketch. Hiệu hai đại lượng, F − P − C + B, là tương tác trên thang đang đo. Các đường cung cấp đầu vào trực tiếp được kiểm soát. CLS và các patch có thể đã trao đổi thông tin ở những block trước khi đến vị trí nhận. Kết quả không xác định nơi thông tin xuất hiện lần đầu. P có 48 nguồn nên không thể chia mức giảm cho từng cạnh.

Phép thử vận dụng [path patching của Wang và cộng sự](https://arxiv.org/pdf/2211.00593#page=5). [Shi và cộng sự](https://openaccess.thecvf.com/content/CVPR2026/papers/Shi_Vision_Transformers_Need_More_Than_Registers_CVPR_2026_paper.pdf) đã nghiên cứu cách ViT lưu trữ thông tin toàn ảnh trong nền, và [Ma và cộng sự](https://arxiv.org/abs/2611.40443) phân tích đường đọc CLS trực tiếp. Chỉ quan sát một ô trắng đạt AP cao chưa đủ để tuyên bố tính mới hoặc gán nó cho một register.

## Kết quả chọn một patch khi không có nhãn

Với từng vị trí, tìm 200 photo gần nhất của B, C và P trên toàn bộ gallery. Chọn vị trí có nhiều photo nhất nằm trong cả hai danh sách C và P nhưng ngoài B. Hòa lấy chỉ số nhỏ nhất. Dùng **riêng vector F của vị trí đã chọn** để xếp hạng cả gallery. Lưu mọi chỉ số trước khi chấm. Đối chứng giao thô bỏ điều kiện ngoài B. Đối chứng ghép lệch so tập P ngoài B của một vị trí với tập C ngoài B ở vị trí kế tiếp trong cùng nhóm trắng hoặc có nét. Bộ chọn không dùng nhãn, danh sách lớp, văn bản hay sketch khác.

| Lựa chọn | Ext-1 mAP@all | P@100 | Ext-2 mAP@200 | P@200 |
|---|---:|---:|---:|---:|
| FP toàn ảnh | 69,16 | 76,85 | 64,69 | 61,53 |
| Gần FP nhất | 66,96 | 73,89 | 63,29 | 60,26 |
| [Bộ chọn gallery 12/200/400](README.md) | 74,36 | 79,52 | 69,80 | 67,67 |
| Tâm nhóm photo trực tiếp | 78,67 | 80,16 | 69,25 | 67,76 |
| Chọn đều ở 49 vị trí, kỳ vọng | 19,94 | 21,22 | 21,37 | 18,86 |
| Giao thô | 13,81 | 13,80 | 8,80 | 6,41 |
| Ghép lệch vị trí | 16,55 | 17,72 | 14,94 | 12,66 |
| **Giao ngoài B tại cùng vị trí** | **16,27** | **17,26** | **13,63** | **11,05** |

Chênh lệch so với ghép lệch là −0,28 [−1,35, +0,95] và −1,31 [−2,30, −0,27]. Khi chọn bằng nửa A và truy hồi trên B, chênh lệch là −0,10 và −1,93. Đổi chiều được −0,10 và −1,85. Bộ chọn theo giao ngoài B thấp hơn FP 52,89 và 51,06 điểm trên toàn bộ mỗi split. Trong nhóm khó do hai danh sách QG trước đây cùng bỏ lỡ lớp đúng, chính bộ chọn đạt 6,38 và 4,14, so với 12,44 và 14,66 của FP. QG chỉ dùng cho phân nhóm hậu kiểm.

| Đặc điểm | Ext-1 | Ext-2 |
|---|---:|---:|
| Tổng sketch | 14.179 | 12.694 |
| Tỷ lệ bộ chọn lấy ô trắng | 77,44% | 83,14% |
| Tỷ lệ sketch có ô trắng tốt hơn mọi ô có nét | 9,49% | 10,17% |
| Tìm đúng ô trắng tốt nhất khi trắng thắng | 34/1.345 | 68/1.291 |
| Bộ chọn gallery cũ tìm đúng trong cùng nhóm | 326/1.345 | 157/1.291 |
| Số sketch có nhiều vị trí hòa điểm cao nhất | 1.484 | 1.323 |
| Số sketch có điểm cao nhất bằng 0 | 0 | 0 |
| Lọt ba hạng AP đầu khi có patch vượt FP | 5,77% | 4,42% |
| Bộ chọn cũ lọt ba hạng AP đầu trong cùng nhóm | 69,76% | 54,76% |

Điểm cao nhất trung bình tương ứng 27,19 và 30,96 photo trong 200. Những ảnh cùng được đưa vào danh sách có thể thuộc lớp sai. Điều kiện lọt ba hạng đầu tính cả hòa ở hạng ba. Mẫu tương ứng có 13.197 và 10.896 sketch. Xem [kết quả chọn Ext-1](patchstudy/ink_retrieval_1.json) và [Ext-2](patchstudy/ink_retrieval_2.json).

### Sai vì chọn nhóm ô hay vì xếp sai trong nhóm?

Dùng [phân rã hậu kiểm](INPUT_PATHS_REGRET.md) sau khi thấy tỷ lệ chọn ô trắng ở Ext-1. Với mỗi sketch, gọi A là AP tốt nhất của 49 ô, G là AP tốt nhất trong nhóm trắng hoặc có nét chứa vị trí được chọn, a là AP vị trí được chọn. Hiệu A − a bằng tổng hai dòng đầu bảng. Không xem hai phần này là các đại lượng nhân quả.

| Phép đo trên toàn split | Ext-1 | Ext-2 |
|---|---:|---:|
| A − G, phần mất khi cố định nhóm đã chọn | 29,67 | 29,86 |
| G − a, phần mất ngay trong nhóm đã chọn | 37,22 | 42,48 |
| Trần khi dùng nhãn để chọn giữa hai vị trí đứng đầu từng nhóm | 35,85 | 37,01 |
| Cùng trần hai vị trí với điểm gần FP | 69,53 | 68,00 |

Khi chỉ so trong các ô có nét, ứng viên đứng đầu theo điểm giao thắng một ô có nét khác lấy đều về AP ở 41,57% [37,65, 45,56] và 42,05% [38,45, 45,91]. Với các ô trắng là 56,17% [52,83, 59,47] và 48,55% [45,83, 51,73]. Tính nửa khi hòa AP. Cần ít nhất hai ô trong nhóm. Dù có nhãn để sửa quyết định chọn nhóm, trần hai ứng viên vẫn thấp hơn FP 33,31 và 27,68 điểm. Sai lệch nhóm không giải thích hết thất bại.

## Tách hai đường truyền đến một vị trí trắng

Dùng lại phép tách hai nửa gallery với seed 42. Chọn theo **AP có nhãn trên nửa nguồn**. Chỉ lấy những sketch mà ô trắng tốt nhất thắng nghiêm ngặt mọi ô có nét. Cố định vị trí trắng đó và vị trí có nét tốt nhất trên nguồn. Không chọn lại sau khi can thiệp. Đo AP của cùng vị trí trên nửa đích. Các điểm dưới đây chỉ mô tả mẫu đã chọn bằng nhãn. Ext-1 đo AP toàn nửa, Ext-2 đo AP@100. Mỗi nửa có 8.550 photo trên Ext-1 và 6.276 photo trên Ext-2. Hai hướng dùng chung sketch và lớp.

| Ô trắng thắng ở nguồn | Số sketch | B | C | P | F | F − P [95%] | F − C [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ext-1 A → B | 1.389 | 7,92 | 8,43 | 53,98 | 69,96 | +15,98 [10,97, 20,72] | +61,53 [48,63, 72,94] |
| Ext-1 B → A | 1.317 | 7,56 | 7,96 | 53,04 | 68,05 | +15,01 [10,54, 19,09] | +60,09 [46,96, 71,94] |
| Ext-2 A → B | 1.135 | 12,26 | 12,60 | 49,70 | 63,40 | +13,70 [9,55, 18,55] | +50,80 [37,13, 67,12] |
| Ext-2 B → A | 1.187 | 10,99 | 13,23 | 44,69 | 56,54 | +11,84 [7,52, 17,75] | +43,31 [24,43, 66,55] |

Trong mẫu đã lọc này, cả hai phép thay nguồn đều làm giảm AP với cận dưới dương của F − P và F − C ở cả bốn hàng. Đạt tiêu chí cơ chế **trong nhóm ô trắng thắng ở nguồn**. Khi các patch còn lại cấp tín hiệu từ ảnh trắng, hiệu C − B chỉ +0,51, +0,41, +0,34 và +2,24 điểm, cả bốn khoảng chứa 0. Hiệu tương tác trên AP lần lượt +15,47 [10,57, 20,27], +14,60 [10,37, 18,54], +13,36 [8,95, 18,57] và +9,60 [3,19, 17,39].

Trong cùng các sketch, hiệu F − P của vị trí có nét tốt nhất nguồn là +4,02, +3,85, +6,16 và +5,72. Tại ô trắng, hiệu này cao hơn lần lượt +11,95 [7,56, 16,10], +11,16 [7,51, 14,67], +7,55 [3,07, 12,34] và +6,13 [1,73, 12,15]. Do đã chọn nhóm dựa trên điều kiện ô trắng thắng ở F, không suy rộng sự chênh lệch này cho hai loại token nói chung.

Trong nhóm khó được xác định chỉ bằng nửa nguồn, số ca trắng thắng là 329, 321, 263 và 258. F − P ở các vị trí này lần lượt +8,49, +9,28, +11,09 và +9,69. Cả bốn khoảng đều dương. Hiệu F − C cũng dương, lần lượt +22,76, +23,80, +30,71 và +24,03. [Ext-1](patchstudy/ink_effect_1.json) · [Ext-2](patchstudy/ink_effect_2.json).

Sự hiện diện đồng thời của CLS và các patch khác có ích ở những vị trí trên. Điều kiện hai đường độc lập cùng truy hồi được một photo đòi hỏi mỗi đường tự cung cấp đủ thông tin để xếp hạng cao. Đường chỉ nhận CLS có AP gần mốc ảnh trắng trong nhóm này. Kết quả làm suy yếu cơ sở của cách chọn bằng giao hai danh sách. Việc cùng có tác dụng khi cả hai hiện diện và việc từng đường tự tìm được cùng ảnh là hai giả thuyết khác nhau.

## Điều gì xảy ra khi bỏ bước chọn theo AP?

Trong [phép kiểm tra bổ sung](INPUT_PATHS_BIAS.md), giữ mọi sketch có cả hai loại ô. Có 14.179 sketch ở Ext-1 và 12.692 ở Ext-2. Hai sketch Ext-2 có nét ở cả 49 ô chỉ được loại khỏi cặp so sánh này. Chấm trên toàn gallery. Với từng sketch, tính trung bình AP theo các ô trắng và trung bình AP theo các ô có nét, sau đó tính hiệu trong cùng sketch. Cách này cho mỗi sketch cùng trọng số dù số ô ở mỗi nhóm khác nhau. Không dùng nhãn để chọn vị trí.

| Split và loại ô | B | C | P | F | F − P [95%] | F − P − C + B [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Ext-1 trắng | 5,57 | 6,07 | 5,71 | 7,22 | +1,51 [0,95, 2,06] | +1,01 [0,23, 1,83] |
| Ext-1 có nét | 6,91 | 7,44 | 37,85 | 43,80 | +5,94 [4,55, 7,27] | +5,41 [3,93, 6,86] |
| Ext-2 trắng | 6,58 | 6,09 | 8,09 | 9,31 | +1,21 [0,51, 1,84] | +1,71 [0,71, 3,24] |
| Ext-2 có nét | 7,21 | 8,07 | 39,63 | 44,72 | +5,09 [3,43, 6,81] | +4,24 [2,05, 6,48] |

**Thứ tự đảo chiều** khi xét mọi vị trí. Hiệu F − P của ô trắng trừ hiệu tương ứng của ô có nét là **−4,43 [−5,74, −3,12]** và **−3,88 [−5,61, −2,20]** điểm AP. Như vậy kết luận về một ô trắng thắng ở nguồn không đại diện cho ô trắng thường gặp. So với phép chuyển nửa, cả cách chọn, số lượng photo và mức cắt ở Ext-2 đều thay đổi. Hai phép đo chưa tách riêng mức đóng góp của từng thay đổi.

![Tác dụng của CLS khi cố định một patch nhận và thay đổi các patch cung cấp thông tin](patchstudy/ink_input_paths.png)

Hai dòng trên mỗi biểu đồ xét ô trắng đã thắng ở nửa nguồn. Hai dòng dưới xét mọi ô theo loại trên toàn gallery. Mỗi chấm đo chênh lệch tại cùng vị trí. [Mã vẽ](patchstudy/ink_plot_paths.py) · [Ext-1](patchstudy/ink_bias_1.json) · [Ext-2](patchstudy/ink_bias_2.json).

### Tương tác có xuất hiện trước khi xếp hạng?

Đặt biên bằng 100 lần hiệu giữa cosine trung bình của photo cùng lớp và cosine trung bình của photo khác lớp. Biên là hàm tuyến tính của vector truy vấn đã chuẩn hóa. Phép đo này bỏ bước sắp hạng và cắt danh sách, vẫn giữ phép chuẩn hóa và các biến đổi phi tuyến trong encoder. Chỉ dùng nhãn sau khi khóa vị trí.

| Tương tác F − P − C + B | Ext-1 trắng | Ext-1 có nét | Ext-2 trắng | Ext-2 có nét |
|---|---:|---:|---:|---:|
| Precision | +1,34 [0,30, 2,41] | +5,57 [3,86, 7,26] | +0,85 [0,34, 1,34] | +4,09 [1,92, 6,30] |
| Biên cosine | +0,46 [−0,30, 1,21] | +2,79 [1,94, 3,62] | +0,36 [−0,22, 0,97] | +1,90 [1,06, 2,77] |

Với ô có nét, tương tác dương trên cả ba thang đo ở cả hai split. Với ô trắng, khoảng của tương tác trên biên cosine chứa 0 ở cả hai split. Dữ liệu chưa đủ để kết luận rằng hai nguồn cùng làm tăng biên vượt tổng các tác dụng riêng tại một ô trắng điển hình.

### Tại các vị trí do từng bộ chọn xác định

Giữ cố định vị trí mà từng bộ chọn đã lưu trước khi chấm. Ở vị trí của bộ chọn gallery cũ, hiệu F − P là +3,19 [2,10, 4,35] và +2,86 [1,68, 4,17]. Tại patch gần FP nhất, hiệu tương ứng là +3,22 [1,89, 4,57] và +2,92 [1,49, 4,46]. Bộ chọn theo giao đạt +3,02 [2,04, 4,03] và +1,41 [0,72, 2,06]. Một patch có thể được cải thiện nhờ CLS mà AP cuối cùng vẫn thấp.

Bộ chọn cũ lấy ô trắng ở 871 và 747 sketch, mAP trong các nhóm này là 72,15 và 76,35. Bộ chọn theo giao lấy ô trắng ở 10.980 và 10.554 sketch, mAP tương ứng 7,19 và 7,80. Thành phần các nhóm khác nhau. Không thể dùng hiệu hai con số này để ước lượng mức tăng khi đổi bộ chọn trên cùng sketch.

## Quyết định nghiên cứu

Dừng cách chọn dựa trên giao hai danh sách. Điểm toàn tập thấp hơn chọn đều, và ghép đúng vị trí không vượt ghép lệch. Không loại mọi ô trắng vì vẫn có những trường hợp bộ chọn cũ khai thác được chúng. Các mức +5,94 và +5,09 ở trên đo tổn thất nếu thay CLS trong một mạng đang hoạt động. FP và các patch gốc vốn đã có CLS. Chưa có mức tăng mới so với FP.

Câu hỏi tiếp theo là phần nào trong đầu vào từ CLS giúp một patch có nét phân biệt photo cùng lớp. Có thể giữ 48 patch khác từ sketch và tách hai biến ở CLS, lần lượt là key điều khiển trọng số attention và value mang nội dung cộng vào dòng nhận. Đo bốn tổ hợp ở cùng vị trí trên mọi sketch, cả bằng biên cosine và AP. Trước khi đề xuất bộ chọn, cần kiểm tra xem tín hiệu đo được có phân biệt patch tốt với patch kém trong cùng sketch khi hai patch gần FP tương đương hay chỉ phản ánh mức phụ thuộc chung vào CLS. Đây là đề xuất kiểm định tiếp theo, chưa có kết quả cho phép tách key và value.

## Kiểm tra và giới hạn

- Chạy trong `training-free.ipynb` trên hai phiên T4 liên tiếp. Phiên đầu ngắt sau khi thu cả hai bảng truy hồi chính. Trong phiên sau, vector gốc, vector can thiệp, lượng mực, vị trí và điểm chọn, AP / precision từng hàng cho cả ba gallery đều khớp hàm băm của phiên đầu trên từng split. Các bảng chính giữ nguyên kết quả phiên đầu. Ba thứ tự QG ở Ext-2 cũng khớp để tái lập các nhóm. [Chi tiết khôi phục](INPUT_PATHS_REPLAY.md).
- Kiểm tra riêng 72 bộ vị trí và điều kiện với attention gốc, sai khác tọa độ dưới 0,000001. Trên đủ 26.873 sketch, F khớp token gốc trong 0,0000065 và B trên 862.522 vị trí trắng khớp token của ảnh trắng trong 0,0000012. Đối chiếu 73.500 phép đếm trên tập thử nhân tạo và 14.994 giá trị điểm từ các danh sách photo thực. Ba gallery gồm tập đầy đủ, nửa A và nửa B.
- [Đối chiếu Ext-1](patchstudy/ink_recheck_1.json) và [Ext-2](patchstudy/ink_recheck_2.json) với KD-SBIR trên 26.873 thứ tự chính, sai khác tối đa dưới 0,000023 AP khi giữ nguyên thứ tự. Dùng cosine trực tiếp trên mẫu 1.440 và 1.344 sketch, sai khác AP lớn nhất lần lượt dưới 0,00025 và 0,00451 điểm. Chưa xác định nguyên nhân của sai khác khi xếp lại từ cosine. Đối chiếu thêm 576 thứ hạng can thiệp trên hai nửa, sai khác AP dưới 0,000016.
- Sketchy Ext-1 có 14.179 sketch, 17.100 photo, 25 lớp. Ext-2 có 12.694 sketch, 12.552 photo, 21 lớp. Hai split có bốn lớp chung và đều được dùng để phát triển. Khoảng 95% lấy 10.000 lần bootstrap ghép theo lớp, seed 42. Hậu kiểm không hiệu chỉnh nhiều phép so. Phép tách gallery giữ nguyên mọi ảnh như giao thức ban đầu, kể cả số ít vector trùng giữa hai nửa. Mỗi phía giữ nguyên bộ chấm KD-SBIR và cách xử lý ảnh như trước. TU-Berlin chưa dùng.
- Không sử dụng cấu trúc lớp, mô hình bổ sung hoặc truy vấn sketch khác để chọn. Hình trắng làm mốc can thiệp có thể tạo trạng thái ngoài phân bố trong mô hình. AP phụ thuộc thứ tự, mức cắt và trường hợp hòa. Các số đo trong nhóm đã lọc theo nhãn không thay thế đánh giá một phương pháp trên toàn tập.
