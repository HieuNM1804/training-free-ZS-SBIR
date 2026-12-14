# Một từ có thể kéo cả nhóm photo sai lên cao đến đâu?

Trên Ext-1 và Ext-2, khoảng 48% và 63% lượt trượt của phương pháp chính có thể đổi thành trúng nếu biết trước từ nào cần bỏ. Trong số đó có 494/551 và 384/461 lượt chỉ có đúng một lựa chọn thành công trong 601 từ. Chọn từ có xác suất lớn nhất phía sketch làm số trượt tăng. **Biết có một từ gây lỗi chưa đủ để nhận ra nó khi truy hồi.**

## Phép can thiệp

Giữ nguyên từng ảnh, điểm hình học G, vector B1 và phân bố từ y của từng photo. Với mỗi sketch có phân bố p, tính S = G Σ p(w)y(w). Lần lượt bỏ một số hạng của tổng trên **mọi photo**. Không tính lại B1. Nếu p(w) < 1, chuẩn hóa lại p sau khi bỏ từ chỉ nhân các điểm với cùng một hằng số dương. Xem [mã tính](../../../tf_sbir/lexical_deletion_diagnostic.py) và [chương trình Kaggle](../../../experiments/single_word_fragility/study.py).

Một lượt trượt có ít nhất K photo sai lớp cao điểm hơn photo đúng tốt nhất. K bằng 100 / 200. Khi tính đối chứng, bằng điểm không tính là cao hơn. Trạng thái ban đầu của từng truy vấn trùng [phép đo đã lưu](../lexical-rank-decomposition/README.md). Tổng và hiệu tính bằng float64 từ đầu vào float32. Có đường tính lại nếu phép trừ gần triệt tiêu, không cần dùng trong hai lượt này. Chỉ số ở đây đo sự xuất hiện của ít nhất một photo đúng trong top K, không đo mAP.

| Dạng điểm | Trượt | Cứu được bằng ít nhất một từ | Trong nhóm này chỉ một cách cứu | Ca trúng có thể bị làm hỏng |
|---|---:|---:|---:|---:|
| B1 × trùng từ CLS, Ext-1 | 1.351 | 624 | 537 | 986 |
| B1 × trùng từ CLS, Ext-2 | 986 | 525 | 437 | 774 |
| Cục bộ, Ext-1 | 1.151 | 551 | 494 | 1.186 |
| Cục bộ, Ext-2 | 726 | 461 | 384 | 698 |

Riêng các ca đang trúng theo G nhưng trượt sau khi nhân trùng từ, có thể cứu 384/496 và 337/460 ở B1, 372/537 và 376/511 ở cấu hình cục bộ. Đây là cận trên hậu kiểm của phép bỏ một từ, cho phép giữ nguyên ca đã trúng.

## Từ nào liên quan đến biên trượt?

Mỗi ô ghi **số ca cứu được / số ca làm hỏng** nếu áp dụng cho mọi sketch. Từ giải thích cho một photo tối đa hóa p(w)y(w). Ba hàng cuối dùng nhãn. Hàng photo đầu bảng dùng thứ tự gallery, ngoài phạm vi thuật toán độc lập từng cặp.

| Cách chọn | B1 Ext-1 | B1 Ext-2 | Cục bộ Ext-1 | Cục bộ Ext-2 |
|---|---:|---:|---:|---:|
| Kỳ vọng khi rút theo p | 88,1 / 176,4 | 63,6 / 109,3 | 30,6 / 96,7 | 19,6 / 31,5 |
| Từ đứng đầu sketch | 238 / 531 | 164 / 356 | 222 / 573 | 155 / 284 |
| Từ giải thích photo đầu bảng | 372 / 581 | 285 / 371 | 369 / 693 | 272 / 305 |
| Từ của photo sai đầu tiên | 372 / 383 | 285 / 287 | 369 / 295 | 272 / 203 |
| Từ của photo sai thứ K | 563 / 102 | 465 / 71 | 505 / 28 | 411 / 30 |
| Từ của photo đúng đầu tiên | 112 / 976 | 37 / 748 | 84 / 1.165 | 19 / 683 |

Khi trượt, photo sai thứ K cũng đứng thứ K toàn bảng. Khi trúng, chọn photo sai thứ K có thể đi rất xa xuống dưới K. Chính việc dùng nhãn để chọn ứng viên tạo lợi thế hậu kiểm. Không thể suy ra rằng nên xóa từ ở hạng K toàn bảng hay dùng K để thiết kế điểm. Việc xóa từ ảnh hưởng tới cả nhóm đúng lẫn nhóm sai.

## Lỗi lặp ở bản vẽ khác thế nào?

Với mỗi lượt chỉ có một cách cứu, đo tỷ lệ **vừa trượt vừa được cứu bằng cùng từ** trong mọi bản vẽ khác cùng ảnh mẫu. Đối chứng dùng tất cả bản vẽ từ photo khác cùng lớp. Lấy trung bình theo lượt gốc, không điều kiện hóa bản vẽ thứ hai trên việc nó có trượt hay không.

| Cấu hình | Cùng nguồn Ext-1 / Ext-2 | Khác nguồn cùng lớp Ext-1 / Ext-2 |
|---|---:|---:|
| B1 × trùng từ CLS | 5,97% / 5,05% | 1,95% / 1,48% |
| Cục bộ | 7,09% / 4,98% | 2,51% / 1,38% |

Tín hiệu có liên hệ với vật thể nhưng xác suất lặp tuyệt đối thấp. Cùng một từ cũng có thể hữu ích ở sketch khác. Mỗi sketch được chấm riêng, ghép theo nguồn chỉ sau khi có kết quả. Bản vẽ không cho biết ý định của tác giả.

## Tiền lệ và kiểm tra

[Necessary and Frequent Terms in Queries](https://people.cs.umass.edu/~jpjiang/papers/sigir14_query_term_properties.pdf) phân biệt các thuộc tính của từ truy vấn và khảo sát bỏ từ. [Counterfactual Explanations for Ranking Models](https://joelrorseth.github.io/documents/counterfactuals-for-rankers.pdf) kiểm tra những tập từ trong tài liệu có thể thay đổi đánh giá liên quan. Ở đây một lần can thiệp thay đổi cùng một tọa độ ẩn của sketch trên toàn gallery, kiểm tra cả 601 khả năng và tách hai hướng thay đổi của biên top K. Phép bỏ từ tự nó đã có tiền lệ.

[Ext-1](results/deletions-sketchy_1.json) · [Ext-2](results/deletions-sketchy_2.json) · [Bộ kiểm tra](../../../experiments/single_word_fragility/verify.py). Mỗi tệp NPZ lưu kết quả nhị phân theo từ bằng packbits theo trục 1. Chạy trên hai T4 Kaggle, seed 42, CLIP ViT-B/32 cố định, không cập nhật, 601 từ và 4.096 photo seen cho nhánh cục bộ. Giữ nguyên 14.179 / 12.694 sketch và 17.100 / 12.552 photo, gồm mọi dòng trùng. Cả hai split là thăm dò, có bốn lớp chung. Không dùng TU để xây dựng chẩn đoán này.

```powershell
python -m experiments.single_word_fragility.verify
python -m pytest tests/test_lexical_deletion_diagnostic.py -q
```
