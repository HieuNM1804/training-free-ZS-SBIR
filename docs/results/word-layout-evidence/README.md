# Khi chênh lệch điểm từ tăng 23% nhưng thứ hạng gần như giữ nguyên

[Thí nghiệm về độ sâu](../relation-origin/README.md) cho thấy cấu trúc của sketch ở đầu vào khớp với cấu trúc của photo sau block 8. So trực tiếp hai bố cục có thể gây bất lợi cho ảnh cùng lớp khác tư thế. Ở đây mỗi ảnh tự kiểm tra liệu những patch ủng hộ một từ có cùng cấu trúc với chính ảnh đó. Hai ảnh chỉ cần khớp qua từ.

**Kết quả âm.** Mức chênh lệch điểm từ giữa photo cùng lớp và khác lớp tăng 23,91% / 22,68%. Hai pilot cho thay đổi mAP +0,066 / −0,075 điểm. Khoảng 86% mức tăng chênh lệch trên cả hai split do một hệ số chung nhân vào mọi photo của từng truy vấn. Hệ số này không thể đổi thứ tự trong số học chính xác.

## Phép kiểm tra trong từng ảnh

Đặt R là [phép đọc khoảng cách đã loại thành phần vị trí và độ dời](../patch-relation-geometry/README.md). Với mỗi từ w, lấy tích vô hướng của value patch đã chiếu và chuẩn hóa trong attention cuối với vector từ đã trừ trung bình của 601 vector cùng prompt. Được 49 giá trị xᵢ(w). Thêm cùng một số vào mọi vị trí của từ hay nhân tất cả với cùng một số khác 0 đều không đổi R(x(w)) khi vector khoảng cách sau chiếu khác 0. Từ có đáp ứng hằng nhận điểm kiểm tra bằng 0.

```text
u = R(49 vector sau ln_pre) trên sketch
u = R(49 vector sau block 8) trên photo
a(w) = R(x(w)) · u
p₁(w) = p₀(w) exp(a(w)) / Σᵥ p₀(v) exp(a(v))
```

Giả định hai hướng đơn vị là quan sát Gaussian đẳng hướng phương sai đơn vị cho log likelihood bằng cosine cộng một hằng số. Cả hai phía dùng cùng giả định. Xác suất ban đầu p₀ và các thành phần hình học giữ từ [phương pháp chính](../local-lexical-agreement/README.md). Không dùng thông tin từ gallery để điều chỉnh. Đây là phép kiểm tra một giả thuyết yếu vì tương quan bình phương khoảng cách không xác định vùng nào là vật thể. [Đồng xuất hiện đặc trưng CNN](https://www.sciencedirect.com/science/article/abs/pii/S026288562030041X) và [gộp quan hệ không gian](https://arxiv.org/abs/1411.5190) đã khai thác quan hệ vùng trong truy hồi. Phần kiểm tra ở đây là áp dụng độ sâu khác nhau trên hai miền cho đáp ứng từng từ và tách ảnh hưởng đến thang điểm.

[Mã đo](../../../tf_sbir/word_layout_evidence.py) · [Chấm pilot](../../../experiments/word_layout_evidence/study.py)

## Kết quả của 32 sketch cố định mỗi lớp

| Đường đọc cho sketch / photo | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Giữ nguyên | 76,541 / 80,931 | 75,905 / 73,413 |
| Block 0 / 8 theo giả thuyết | 76,607 / 80,793 | 75,830 / 73,396 |
| Block 8 / 0 | 76,588 / 80,960 | 75,844 / 73,437 |
| Block 0 / 0 | 76,550 / 80,733 | 75,733 / 73,302 |
| Block 8 / 8 | 76,645 / 81,008 | 75,885 / 73,517 |
| Chỉ sketch, block 0 | 76,595 / 80,769 | 75,834 / 73,333 |
| Chỉ photo, block 8 | 76,549 / 80,954 | 75,897 / 73,473 |
| Tỷ phần h / block 8 | 76,597 / 80,783 | 75,820 / 73,390 |
| Tráo liên hệ giữa vị trí và đáp ứng từ | 76,521 / 80,883 | 75,790 / 73,366 |
| Tráo từ nhận trọng số | 76,413 / 80,853 | 75,358 / 73,151 |

Dùng 800 / 672 truy vấn với tất cả 17.100 / 12.552 photo, kể cả bản sao. Đổi từ đứng đầu ở 8,50% / 8,05% sketch và 1,88% / 1,66% photo trên hai bộ đầy đủ. Mức tăng mAP của giả thuyết có khoảng 95% theo lớp [−0,262, 0,382] và [−0,506, 0,380]. Trung bình đều là 76,218 so với 76,223 của mốc gốc. Không đạt quy tắc chạy tiếp được ghi trong chương trình. Không chọn lại một đối chứng làm phương pháp, không chấm mAP toàn bộ hay thử TU.

[Ext-1](results/pilot-sketchy_1.json) · [Ext-2](results/pilot-sketchy_2.json)

## Kiểm tra độ lớn và hướng từ bằng mọi thứ tự thay thế

Tích của hai phân bố có dạng L(q,g) = ‖q‖ ‖g‖ cos(q,g). Bốn thành phần thay đổi là độ lớn và hướng của q, độ lớn và hướng của g. Tính điểm của 16 tổ hợp dùng giá trị trước hoặc sau thay đổi cho từng thành phần. Vector lai là phép can thiệp vào điểm, không cần là phân bố chuẩn hóa tổng. Với mỗi sketch, đo hai chênh lệch riêng trên toàn bộ 14.179 / 12.694 truy vấn.

- Chênh lệch mẫu lấy điểm photo mẫu trừ trung bình điểm các photo khác cùng lớp.
- Chênh lệch lớp lấy trung bình các photo cùng lớp trừ mẫu so với trung bình photo khác lớp.

Tính đóng góp Shapley bằng trung bình thay đổi khi thay từng thành phần theo 24 thứ tự. Mỗi cột của bảng là phần trăm của thay đổi trung bình chênh lệch L, trước khi nhân hình học. Các thành phần có thể âm. Không diễn giải thành phần trăm thay đổi AP.

| Thành phần | Lớp Ext-1 | Lớp Ext-2 | Mẫu Ext-1 | Mẫu Ext-2 |
|---|---:|---:|---:|---:|
| Độ lớn sketch | 86,32 | 85,78 | 79,33 | 87,69 |
| Hướng sketch | 8,30 | 10,01 | 2,56 | −1,69 |
| Độ lớn photo | 5,56 | 4,45 | 17,47 | 12,35 |
| Hướng photo | −0,18 | −0,24 | 0,63 | 1,65 |

Độ lớn sketch chiếm 86,32% [82,28, 89,70] và 85,78% [80,70, 90,05] tăng chênh lệch lớp. Lấy mẫu lại theo lớp 5.000 lần với seed 42 rồi tính lại tỷ lệ của tổng. Tổng chênh lệch lớp đi từ 0,06081 lên 0,07535 và từ 0,04612 lên 0,05659. Các giá trị này có cùng điểm yếu về thang số. Nếu chỉ thay ‖q‖, mọi ứng viên của cùng sketch nhận hệ số dương ‖q₁‖ / ‖q₀‖. Phần hình học cố định, nên xếp hạng giữ nguyên. Giữ độ lớn sketch cũ, thay ba phần còn lại đạt 76,60651 / 75,82981 mAP. Thay cả bốn đạt 76,60651 / 75,82959. Qua hai cặp phép thử thay riêng độ lớn, một số AP từng truy vấn vẫn lệch tối đa 0,2262 điểm phần trăm trong phép đổi thang và xếp hạng số thực hữu hạn.

[Ghi 16 tổ hợp](../../../experiments/word_layout_evidence/explain.py) · [Tính đóng góp](../../../tf_sbir/lexical_score_attribution.py) · [Ext-1](results/shapley-sketchy_1.json) · [Ext-2](results/shapley-sketchy_2.json)

Hai T4 trên Kaggle, CLIP ViT-B/32 cố định, seed 42, từng ảnh gốc một lượt, 601 từ công khai, 4.096 photo seen cố định. Không đổi k, β, prompt hay evaluator. Không hoán vị pixel, chỉ tráo chỉ số trong đối chứng sau khi có đặc trưng. Chỉ dùng nhãn để tạo pilot và đo sau khi chấm. Cả hai split đã dùng cho nghiên cứu, có bốn lớp chung.

```powershell
python -m experiments.word_layout_evidence.verify
python -m pytest -q tests/test_word_layout_evidence.py
```
