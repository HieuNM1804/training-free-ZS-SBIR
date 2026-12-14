# Cùng một từ và cùng mức xác suất, vì sao lần này cần giữ, lần khác cần bỏ?

Đầu vào của phân tích là [601 lần bỏ một đóng góp khỏi mọi photo](../single-word-fragility/README.md). Chỉ xét truy vấn mà **đúng một từ** có thể thay đổi việc tìm thấy ít nhất một photo đúng lớp trong top K. Từ đó là *cần giữ* nếu bỏ nó làm trượt, *gây trượt* nếu bỏ nó làm trúng. Giữ nguyên B1. Hai vai trò được định nghĩa theo thứ hạng và ngưỡng của benchmark. Không đồng nhất với tên đúng do con người xác nhận.

Một từ có thể mang cả hai vai trò. Trong 494 / 384 ca gây trượt của phương pháp chính, chỉ có 34 / 24 từ khác nhau. Từ của 481 / 366 ca cũng xuất hiện với vai trò cần giữ ở truy vấn khác. Có 1.101 / 637 ca chỉ một từ cần giữ. Phân tích không dùng tên lớp để chọn từ.

## So sánh có điều kiện

Với một ca gây trượt, lấy hai ca cần giữ cùng từ có log(p/(1−p)) gần nhất về từng phía. Nội suy tuyến tính các phép đo giữa hai ca này tại đúng log odds của ca gốc. Giữ những ca có đủ hai phía, không ngoại suy. Trừ kết quả ca gây trượt khỏi mức nội suy cần giữ. Đổi chiều bằng cách dùng ca cần giữ làm gốc và vẫn báo cần giữ trừ gây trượt. Đây là so sánh mô tả có điều kiện. Không có hai sketch tổng hợp hay ảnh được biến đổi.

- Chiều đầu có 370 / 269 ca gốc thuộc 20 / 15 từ, dùng 278 / 140 đối chứng khác nhau. Trung vị độ rộng khoảng nội suy là 0,110 / 0,276 log odds. Phân vị 90% là 0,611 / 0,830.
- Chiều ngược có 434 / 215 ca gốc thuộc 18 / 13 từ. Tín hiệu trung bình có thể khác vì đổi tập có thể ghép. Các khoảng 95% lấy mẫu lại 5.000 lần theo **từ** với seed 42. Việc dùng lại đối chứng trong cùng từ được giữ nguyên, sự phụ thuộc giữa các từ chung lớp hoặc vật thể chưa được loại trừ.

Đọc trực tiếp CLIP gốc, đặt L(x,w) = 100 u(x)ᵀ(T(w) − mean(T)). Cả u và mỗi vector từ T đã chuẩn hóa. Trong mỗi cột, cùng một prompt dùng cho cả hai miền để tách ảnh hưởng của pixel khỏi thay đổi câu. Hai cột là các phép đo riêng. Số dưới đây là chênh lệch L trung bình giữa hai vai trò.

| Nơi đọc L sau khi ghép trên sketch gốc | Prompt drawing Ext-1 / Ext-2 | Prompt photo Ext-1 / Ext-2 |
|---|---:|---:|
| Sketch đã chọn | 0,057 / 0,054 | 0,066 / 0,019 |
| Các bản vẽ khác cùng photo nguồn | 4,135 / 4,523 | 3,890 / 4,361 |
| Bản vẽ của photo khác cùng lớp | 5,264 / 5,641 | 4,917 / 5,485 |
| Chính photo nguồn | 8,458 / 11,003 | 8,036 / 10,877 |
| Mọi photo khác cùng lớp | 8,403 / 10,929 | 8,022 / 10,632 |
| Chỉ 99 photo nguồn khác cùng lớp | 8,684 / 11,466 | 8,282 / 11,228 |

**Điều có thể kết luận.** Với prompt drawing, từ được ủng hộ gần như ngang nhau ở sketch đã chọn. Đây là kết quả một phần của điều kiện ghép. Chênh lệch tăng khi nhìn bản vẽ khác cùng vật thể, nhưng còn kém các bản vẽ từ vật thể khác cùng lớp 1,129 [0,671, 1,688] / 1,118 [0,012, 2,433]. Có dấu hiệu cả bản vẽ lẫn vật thể liên quan tới độ mơ hồ. Ở phía photo, chênh lệch của chính ảnh mẫu trừ các photo khác cùng lớp là 0,055 [−0,421, 0,890] / 0,074 [−0,660, 0,668]. Không thấy bằng chứng ổn định cho lợi thế riêng của ảnh mẫu. Đổi chiều ghép vẫn cho chênh lệch lớn ở ảnh khác cùng lớp, 9,318 / 10,538 với prompt drawing.

**Giới hạn.** Nhóm được chọn dựa trên tác động của từ đến một chỉ tiêu theo lớp. Có thể dự kiến trước rằng các lớp có nhiều photo ủng hộ từ sẽ khác nhau. Ảnh mẫu và ảnh cùng lớp nằm trong gallery đã xác định vai trò. Chúng không độc lập với phép chọn mẫu. Các bản vẽ khác không tham gia tính điểm của truy vấn gốc. Không suy được rằng CLIP đã đánh mất mọi tín hiệu trong sketch hoặc có thể dùng nhãn để sửa lỗi. Khi dùng tín hiệu patch của riêng sketch, chênh lệch 0,667 / 0,506 ở chiều ghép đầu đổi thành 0,503 / −0,186 khi đảo chiều. Tín hiệu chưa ổn định.

## Chênh lệch giữa hai miền đến từ đâu trong đầu ra?

Giữ prompt drawing. Lấy chênh lệch hai vai trò ở nhóm photo khác cùng lớp, trừ đi chênh lệch ở nhóm sketch từ vật thể khác cùng lớp. Hai nhóm tránh dùng chính sketch đã chọn và photo nguồn của nó. Mỗi sketch hay photo được tính riêng, trung bình theo từng ca gốc rồi mới so hai vai trò. Khi ghép theo bản vẽ khác, một truy vấn Ext-1 không có bản vẽ thứ hai được loại khỏi phép tương phản này, vẫn có trong mọi bảng truy hồi.

| Thành phần của chênh lệch | Ext-1 | Ext-2 |
|---|---:|---:|
| Tổng đầu ra | 3,139 | 5,288 |
| Attention block 11 | 1,512 | 1,789 |
| MLP block 11 | 0,960 | 0,512 |
| Attention và MLP block 11 | 2,472 [1,953, 3,263] | 2,301 [1,632, 3,041] |
| Attention block 12 | −0,071 | 3,628 |
| MLP block 12 | 0,301 | −1,147 |
| Tổng hai block cuối | 2,702 [1,631, 4,052] | 4,782 [3,516, 5,620] |

Phân rã đúng 26 phần của vector đầu ra bằng trạng thái CLS ban đầu, 12 cập nhật attention, 12 cập nhật MLP và bias cuối. Dùng hai mẫu số thực tế tại đầu ra của từng ảnh, gồm LayerNorm và chuẩn L2. Mỗi phần được chiếu tuyến tính lên từ đã trừ trung bình. Sai số lớn nhất khi khôi phục vector gốc dưới 0,000005. Với nhánh B1 nhân trùng từ CLS, tổng block 11 là 2,124 / 2,396. Với phương pháp chính khi đảo chiều ghép là 2,680 / 3,033. Đóng góp trực tiếp vào đầu ra không dự báo đầy đủ ảnh hưởng khi can thiệp vì các block sau có thể thay đổi.

[Gandelsman và cộng sự](https://arxiv.org/abs/2310.05916) phân rã CLIP theo thành phần và dùng text để diễn giải. [Dreyer và cộng sự](https://arxiv.org/abs/2505.20229) chỉ ra các giới hạn của việc đọc logit trực tiếp để quy trách nhiệm. [Zhou và cộng sự](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhou_Modeling_the_Visual_Ambiguity_of_Human_Sketches_CVPR_2026_paper.pdf) đã nghiên cứu độ mơ hồ của cặp sketch–photo trong huấn luyện. Phần khảo sát ở đây là ghép theo cùng tọa độ từ và mức xác suất có hai tác động thứ hạng trái dấu, rồi tách phần lặp theo vật thể và phần theo lớp trong một CLIP đóng băng.

[Mã đọc](../../../tf_sbir/word_role_trajectory.py) · [Trích xuất](../../../experiments/word_role_trajectory/study.py) · [Đối chứng](../../../experiments/word_role_trajectory/controls.py) · [Ext-1](results/trajectory-sketchy_1.json) · [Ext-2](results/trajectory-sketchy_2.json) · [Đối chứng Ext-1](results/controls-sketchy_1.json) · [Đối chứng Ext-2](results/controls-sketchy_2.json)

Hai Tesla T4 Kaggle, CLIP ViT-B/32 cố định, seed 42, 601 từ, không gradient. Đọc từ đúng 14.179 / 12.694 sketch và 17.100 / 12.552 photo bao gồm mọi dòng trùng. Tất cả thống kê dùng nhiều sketch là chẩn đoán hậu kiểm. Hai split thăm dò có bốn lớp chung. Chưa kiểm định độc lập, chưa hiệu chỉnh nhiều phép thử. Không dùng TU trong nghiên cứu này.

```powershell
python -m experiments.word_role_trajectory.verify
python -m pytest tests/test_word_role_trajectory.py -q
```
