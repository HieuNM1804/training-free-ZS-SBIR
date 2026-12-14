# Khi bỏ đường truyền sớm, điều gì đổi ở lần đọc patch cuối?

Ở [hai lần ghi liên tiếp](../successive-patch-writes/README.md), hiệu ứng bù giữa hai lần CLS nhận thông điệp patch lớn hơn ở photo. Phân tích này tách bốn phần cộng đúng bằng hiệu ứng đó. **Khoảng một phần ba trên Ext-1 và gần một nửa trên Ext-2 liên quan đến hai mẫu số chuẩn hóa.** Phần attention cũng khác giữa hai miền và có tương quan theo lớp cao. Không thể quy toàn bộ chênh lệch cho một đường truyền mới xuất hiện.

## Đồng nhất thức

Gọi hᵢⱼ là đầu vào MLP cuối, fᵢⱼ là đầu ra của chính MLP này với hai thông điệp patch ở trạng thái i,j. Số 1 nghĩa là dùng như gốc, số 0 nghĩa là tắt riêng thông điệp patch tới CLS. Đặt s = h + f. Viết P(s) = ((s − mean(s)) ⊙ gain) W với W là phép chiếu thị giác, b = bias W. Hai mẫu số là σ = √(var(s) + ε) và n = ‖P(s)/σ + b‖₂. Embedding đơn vị là u = (P(s)/σ + b)/n.

Trên mọi bảng bốn trạng thái đặt H(x) = x₁₀ + x₀₁ − x₀₀ − x₁₁. Khi cố định hai mẫu số tại σ₁₁ và n₁₁, bias triệt tiêu. Phần còn lại gồm P(H(h))/(σ₁₁n₁₁) và P(H(f))/(σ₁₁n₁₁). Ở block cuối mỗi đầu vào hᵢⱼ = cᵢ + j mᵢ với cᵢ là CLS sau tự chú ý kèm bias và mᵢ là tổng tín hiệu patch. Do đó H(h) = m₀ − m₁. Các patch đầu vào giống hệt nhau, khác biệt đến từ cách CLS đọc chúng. Hai thành phần ứng với mẫu số tính bằng cách trả mỗi mẫu số về giá trị thực của từng trạng thái, lấy trung bình đóng góp biên qua hai thứ tự trả. Tách riêng hai số này phụ thuộc quy ước, tổng của chúng được xác định khi đã chọn điểm cố định.

[Công thức và phép chạy lại](../../../tf_sbir/patch_write_compensation.py) · [Kiểm thử](../../../tests/test_patch_write_compensation.py). Sai số cộng lại của bốn thành phần dưới 10⁻¹² trong float64. Khi so với bốn embedding float32 đã lưu độc lập, sai lệch H lớn nhất dưới 0,0000014.

## Chênh lệch của hai vai trò từ

![Mức tăng khi bật lại thông điệp patch block 11 tùy trạng thái của block 12 và bốn phần của hiệu hai điều kiện](transmission.png)

Tính [chênh lệch theo cùng từ và log odds](../word-role-trajectory/README.md), dùng ca gây trượt làm gốc, cùng prompt drawing, đọc trên những vật thể khác cùng lớp. Hiệu ở bảng bằng giá trị trên photo trừ giá trị trên sketch, tính bằng logit. Mỗi hàng là có dấu, nên một số phần có thể triệt nhau.

| Phần trong H | Ext-1 | Ext-2 |
|---|---:|---:|
| Đổi thông điệp patch cuối do thay CLS | 1,241 [0,818, 1,722] | 0,994 [−0,015, 2,000] |
| Phản hồi của MLP cuối | 0,131 [−0,221, 0,511] | 0,048 [−0,394, 0,697] |
| Mẫu số LayerNorm cuối | 0,685 [0,501, 0,958] | 0,967 [0,494, 1,675] |
| Mẫu số L2 | 0,013 [−0,041, 0,053] | 0,046 [−0,028, 0,127] |
| Tổng hai mẫu số | 0,699 [0,508, 0,976] | 1,013 [0,588, 1,714] |
| H đầy đủ | 2,071 [1,560, 2,784] | 2,055 [1,211, 2,809] |

Khoảng 95% lấy mẫu lại theo từ như phép đo trước. Khoảng của phần attention trên Ext-2 gồm 0. Khi chuyển cả hai miền sang prompt photo, ước lượng của phần attention là 1,217 / 0,965 và của hai mẫu số là 0,655 / 0,972. Dùng ca gây trượt của B1 nhân độ trùng từ CLS, phần attention với prompt drawing còn 0,796 / 1,148. Không dùng các nhóm này để học hoặc hiệu chỉnh trọng số.

## Đối chứng không chọn theo lỗi

Trên **mọi lớp và cả 601 từ**, lấy trung bình từng tọa độ logit theo lớp trong từng miền, rồi trừ trung bình đều giữa các lớp. Lấy cosine Frobenius của hai ma trận lớp × từ của hai miền. Hai vế dùng cùng loại prompt. Tất cả ảnh giữ nguyên trọng số trong lớp, không cần chỉ định từ nào mô tả từng lớp. Các trung bình theo nhãn chỉ được tạo cho chẩn đoán sau khi mã hóa độc lập.

| Thành phần | Prompt drawing Ext-1 / Ext-2 | Prompt photo Ext-1 / Ext-2 |
|---|---:|---:|
| CLS gốc | 0,780 / 0,761 | 0,750 / 0,733 |
| H toàn phần | 0,788 / 0,821 | 0,774 / 0,810 |
| Thay đổi thông điệp attention | 0,820 / 0,811 | 0,813 / 0,808 |
| Phản hồi MLP | 0,561 / 0,470 | 0,544 / 0,450 |
| Mẫu số LayerNorm | 0,675 / 0,711 | 0,634 / 0,680 |
| Mẫu số L2 | 0,400 / 0,380 | 0,329 / 0,313 |

Độ tương quan phân bố theo lớp có thể lớn trong khi thông tin từng ảnh nhỏ. Với prompt drawing, tích vô hướng trung bình trên các ô của hai ma trận đã trừ trung bình là 0,099 / 0,083 cho thành phần attention, so với 1,507 / 1,590 cho CLS. Phải thử trực tiếp trên từng sketch trước khi gọi đây là cải tiến.

[Rushing và Nanda](https://proceedings.mlr.press/v235/rushing24a.html) đã chỉ ra vai trò của chuẩn hóa khi phân tích tự bù trong mô hình ngôn ngữ. Ở đây phép tách có thêm chuẩn hóa L2 và đầu đọc theo từ của CLIP. Không khẳng định CLIP đã học chủ đích bù lỗi cho đường truyền bị chặn.

[Chương trình](../../../experiments/patch_write_compensation/study.py) · [Ext-1](results/compensation-sketchy_1.json) · [Ext-2](results/compensation-sketchy_2.json). Hai T4 Kaggle, seed 42, 14.179 / 12.694 sketch và 17.100 / 12.552 photo kể cả bản trùng. CLIP ViT-B/32 đóng băng, không gradient. Giao thức thăm dò trên Sketchy. Các khoảng chưa hiệu chỉnh cho nhiều phép thử.

```powershell
python -m experiments.patch_write_compensation.verify
python -m pytest tests/test_patch_write_compensation.py -q
python -m experiments.patch_write_compensation.figure
```
