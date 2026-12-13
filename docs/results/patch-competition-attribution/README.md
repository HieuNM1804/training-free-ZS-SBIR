# Hiệu ứng tương tác dương chưa chứng minh hai thành phần bổ sung thông tin

Trên cả hai split, hai thành phần của [hệ số hỗ trợ từ cục bộ](../local-lexical-agreement/README.md) có tương tác dương khi đo bằng mAP. Đảo dấu đồng thời hai thành phần vẫn cho tương tác dương tương tự. Đối chứng này làm yếu cách giải thích theo hướng hai nguồn thông tin cùng sửa lỗi ngữ nghĩa.

## Phép tách và đối chứng

Với mỗi từ, gọi lᵢ là logit cục bộ đã trừ trung bình 601 logit tại patch i, và zᵢ là đối của log tổng mũ các logit đã trừ trung bình ở patch đó. Log xác suất của từ là lᵢ + zᵢ. Gọi a là phân bố các vị trí của sketch. Đặt

```text
F(x) = log Eₐ exp(x / 2) − ½ log Eₐ exp(x)
I = F(l)
D = F(l + z) − F(l) − F(z)
```

Log hệ số hỗ trợ của từ bằng I + D + F(z). Hạng cuối giống nhau ở mọi từ và bị loại khi chuẩn hóa xác suất từ. Khi l và z đến từ hai vị trí lấy độc lập với cùng phân bố a, F của tổng đúng bằng F(l) + F(z). Vậy D đo tác động của việc dùng cùng vị trí trong tử số và mẫu số. Trừ trung bình theo từ giúp cả phép tách bất biến với việc dịch tất cả logit tại một vị trí. Nó là một quy ước xác định gốc tọa độ, không đảm bảo đây là cách tách duy nhất.

Trên từng sketch, giữ nguyên xác suất gốc P₀ và đổi hướng cộng I, D vào log P₀ bằng phép nhân cả hai với −1. Mọi hiệu log tỷ số vẫn có cùng độ lớn đối với từng cặp từ. Phương sai từng thành phần và hiệp phương sai giữa chúng theo P₀ được giữ nguyên. Phép đổi dấu có thể làm thay đổi entropy sau softmax. Đây là đối chứng cho hướng của hai dịch chuyển.

## Kết quả

| Thí nghiệm | Ext-1 | Ext-2 |
|---|---:|---:|
| P₀ | 76,104 | 75,256 |
| Cộng I | 76,109 | 74,967 |
| Cộng D | 76,083 | 74,985 |
| Cộng I + D | 76,348 | 75,121 |
| Trừ I | 75,564 | 74,912 |
| Trừ D | 75,764 | 74,950 |
| Trừ I + D | 75,503 | 75,100 |

Tương tác là mAP khi cộng cả hai trừ mAP của hai lần cộng riêng rồi cộng lại mAP gốc. Hướng ban đầu cho +0,259 [0,204, 0,317] và +0,425 [0,325, 0,529]. Đảo dấu cho +0,279 [0,212, 0,348] và +0,495 [0,348, 0,655]. Chênh giữa hai hướng là −0,019 [−0,049, 0,009] và −0,069 [−0,212, 0,060]. Mọi khoảng dùng 5.000 bootstrap ghép cặp theo lớp.

Trên mọi truy vấn, phương sai theo P₀ của I + D nhỏ hơn tổng hai phương sai 70,0% / 71,3% khi tính tỷ lệ sau khi cộng theo truy vấn. Ở 1.042 / 1.038 sketch đổi từ đầu, tương quan giữa hai thay đổi của biên điểm là −0,857 / −0,857. Việc chọn theo đổi từ có thể ảnh hưởng tương quan. Phép đo phương sai dùng cả những sketch giữ nguyên từ đầu. Có thể hai thành phần chủ yếu triệt sai lệch của nhau. Phép đối chứng chưa chứng minh nguồn gốc duy nhất của tương tác. Dù tương tác lớn, riêng D làm giảm mAP cả hai split.

Dùng đủ mọi dòng Sketchy, hai T4, seed 42. Đây là chẩn đoán, không dùng kết quả TU. [Công thức](../../../tf_sbir/patch_competition_attribution.py) · [Kiểm tra độc lập](../../../experiments/patch_competition_attribution/study.py) · [Đảo dấu](../../../experiments/patch_competition_attribution/control.py) · [Ext-1](results/symmetric-sketchy_1.json) · [Ext-2](results/symmetric-sketchy_2.json)

```powershell
python -m experiments.patch_competition_attribution.verify
```
