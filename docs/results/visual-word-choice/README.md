# Dùng ảnh seen để phân xử giữa hai từ của sketch

**Kết quả âm.** Lấy một photo đại diện cho mỗi từ rồi chọn từ có photo hợp với sketch hơn làm mAP trên hai pilot thay đổi −0,038 / −0,140 điểm. Từ làm trượt cũng thường được ủng hộ mạnh hơn các phương án khác. So với tín hiệu từ text, sự thay đổi tương đối của mức ủng hộ có thể hữu ích hơn.

## Phép chọn có phân bố chính xác

Gọi p là [phân bố từ của sketch](../local-lexical-agreement/README.md) và yᵢ(w) là bằng chứng từ phía photo ở từng mốc i trong 4.096 photo seen không nhãn. Với một từ w, đặt Bᵢw = yᵢ(w)/∑ⱼ yⱼ(w). Nếu cả cột không có hỗ trợ, dùng phân bố đều. Mô hình giả định hai từ được đề xuất độc lập theo p, rồi mỗi từ lấy một mốc theo cột B của nó. So bằng V, cosine thị giác của [đầu đọc cố định](../static-patch-read/README.md) giữa sketch và từng mốc. Chọn từ có mốc thắng. Chia đôi trường hợp bằng điểm, kể cả trùng ảnh.

Mốc của đối thủ có phân bố r = Bp. Đặt Fᵢ bằng tổng r ở những mốc có V thấp hơn i cộng nửa tổng r ở mức bằng i. Xác suất thắng của từ w là A(w) = ∑ᵢ Bᵢw Fᵢ. Phân bố của từ được giữ là p′(w) = 2p(w)A(w). Tính trực tiếp bằng sắp xếp và tổng tích lũy, không rút mẫu. Chỉ dùng mốc cố định, không có thứ hạng gallery hay sketch khác. Giữ nguyên các điểm B1, V và hiệp phương sai khi thay p bằng p′.

Theo tính đối xứng giữa hai lần đề xuất, ∑p′ = 1. Nếu cả hai đều đề xuất w thì w chắc chắn thắng. Nếu cả hai đều không đề xuất w thì w không thể thắng. Do đó p² ≤ p′ ≤ 2p−p² theo từng phần tử. Đổi dấu V cho phân bố từ thua bằng 2p−p′. [Lý thuyết chọn phương án tốt nhất](https://proceedings.mlr.press/v267/beirami25a.html) và [phân tích khi điểm bằng nhau](https://arxiv.org/pdf/2612.10757) đã có tiền lệ. Phép thử riêng là phân rã bằng chứng thành hai lần đề xuất từ, mỗi lần có một biến ẩn là mốc seen, rồi chuyển chính xác phân bố của lựa chọn về trọng số trùng từ trong SBIR.

## Cùng 800 / 672 sketch, toàn bộ 17.100 / 12.552 photo

| Cơ chế | mAP Ext-1 / Ext-2 | Số lần trượt top K |
|---|---:|---:|
| p ban đầu | 77,124 / 76,355 | 58 / 35 |
| Từ thắng theo V | 77,086 / 76,215 | 58 / 35 |
| Từ thua theo V | 76,683 / 75,900 | 50 / 32 |
| Hoán vị V trên các mốc | 77,109 / 76,604 | 56 / 31 |
| Từ thắng theo cosine B1 | 76,782 / 75,656 | 59 / 36 |
| Đối thủ là mốc đều, chuẩn hóa lại | 77,107 / 76,257 | 58 / 35 |
| Dùng nửa mốc chẵn để đề xuất | 77,042 / 76,226 | 58 / 34 |
| Dùng nửa mốc lẻ để đề xuất | 77,078 / 76,304 | 59 / 34 |

Đề xuất chính có chênh mAP −0,038 [−0,255, 0,178] / −0,140 [−0,673, 0,395] so với gốc. Sửa 3 / 2 truy vấn trượt và đồng thời làm trượt 3 / 2 truy vấn khác. Từ đầu thay đổi trên 9,50 / 8,33% sketch. Khi thay nửa mốc, khoảng cách biến phân toàn phần giữa hai phân bố trung bình là 0,067 trên cả hai. Không đạt [điều kiện đặt trước](../../../experiments/visual_word_choice/study.py). Không chọn một đối chứng làm phương pháp.

[Mã](../../../tf_sbir/visual_word_choice.py) · [Ext-1](results/choice-pilot-sketchy_1.json) · [Ext-2](results/choice-pilot-sketchy_2.json)

## Vì sao từ có hại cũng thắng?

Dùng các [sự kiện bỏ một từ](../single-word-fragility/README.md) từ cấu hình cục bộ cũ để chọn cột đo sau khi tính các xác suất. Trên 2.177 / 1.499 sự kiện, xác suất thắng A theo V vượt 0,5 ở **93,63 / 90,21% từ cần giữ** và **93,84 / 94,77% từ gây trượt**. Trung bình A ở hai nhóm lần lượt 0,669 / 0,660 và 0,683 / 0,664. Text còn nghiêng mạnh hơn về từ gây trượt. Một từ có khả năng cạnh tranh tốt trên bộ mốc vẫn có thể ưu tiên sai lớp trong gallery.

Với nhóm có một từ quyết định, ghép cùng từ và log odds theo [cách nội suy trước](../word-role-trajectory/README.md). Lấy ca gây trượt làm mốc và trừ A của nó khỏi giá trị nội suy của ca cần giữ. Đơn vị là điểm phần trăm. Hai hàng cuối phân biệt hai thứ tự trừ và so sánh.

| Đại lượng | Ext-1, khoảng 95% | Ext-2, khoảng 95% |
|---|---:|---:|
| A theo V | +0,136 [−1,379, 0,930] | −0,132 [−2,204, 1,891] |
| A theo T của B1 | −2,036 [−5,676, −0,109] | −2,694 [−7,690, 2,128] |
| A(V) − A(T) | +2,172 [0,848, 4,732] | +2,562 [−1,699, 8,079] |
| A(V − T) | +3,753 [1,575, 7,724] | +2,284 [−2,259, 8,631] |

Trong chiều nội suy ngược, A(V) − A(T) có chênh +3,106 / +3,719. Hai khoảng Ext-2 đều chứa 0. Phép ghép chưa kiểm soát lớp. Tín hiệu chênh có thể đến từ T thấp hơn ở ca cần giữ, chưa chứng minh V có giá trị bổ sung. Phép kiểm tra tiếp phải so trực tiếp với việc chỉ giảm hỗ trợ text, giữ riêng độ lớn thay đổi và dùng đối chứng ngược dấu.

[Thiết kế chẩn đoán](../../../experiments/visual_word_choice/diagnose.py) · [Ext-1](results/diagnose-sketchy_1.json) · [Ext-2](results/diagnose-sketchy_2.json)

CLIP ViT-B/32 đóng băng, Kaggle T4, không gradient, seed 42, không tạo thêm ảnh, giữ cả các dòng trùng. Ext-1 dùng mAP@all và P@100, Ext-2 dùng mAP@200 và P@200. Khoảng bootstrap 5.000 lần theo lớp cho AP và theo từ cho phép nội suy, chưa hiệu chỉnh nhiều phép thử. Không dùng TU hoặc dò k và β.

```powershell
python -m pytest -q tests/test_visual_word_choice.py
python -m experiments.visual_word_choice.verify
python -m experiments.visual_word_choice.verify_diagnose
```
