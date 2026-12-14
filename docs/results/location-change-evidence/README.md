# Từ thay thế có được ủng hộ ở cùng những vị trí của sketch?

Khi thêm [điểm trùng từ](../lexical-rank-decomposition/README.md), nhiều truy vấn mới trượt vì photo sai được một phần phân bố từ của sketch ủng hộ rất mạnh. Thử giảm điểm theo mức photo làm thay đổi phân bố các vị trí đang ủng hộ từ. Trên pilot, cách này cứu 16 / 10 ca trượt và gây 3 / 2 ca mới. **mAP giảm 0,77 / 0,99 điểm.** Một photo đúng cũng có thể làm CLIP chuyển sự ủng hộ sang một vùng nhỏ của sketch.

## Cận có thể kiểm tra được

Giữ [phân bố từ p của sketch](../local-lexical-agreement/README.md), phân bố y của photo và điểm hình học G. Đặt W = Σ p(w)y(w) và r(w) = p(w)y(w)/W. Phần thưởng J cho phép một số ít từ giải thích được photo bằng KL(p || r).

Tại patch i có khối lượng aᵢ và phân bố từ cục bộ pᵢ. Vì cách cộng bằng chứng ở phương pháp chính dùng căn bậc hai, tỷ lệ patch trong phần đóng góp cho từ w là

```text
A(i|w) = aᵢ √pᵢ(w) / Σⱼ aⱼ √pⱼ(w)
P(i)   = Σw p(w) A(i|w)
R(i)   = Σw r(w) A(i|w)
D      = KL(P || R)
```

Phân bố chung p(w)A(i|w) và r(w)A(i|w) có KL bằng J. Khai triển cùng KL theo vị trí trước cho J = D + Σᵢ P(i) KL(p(w|i) || r(w|i)). Vì vậy 0 ≤ D ≤ J. Các thừa số chỉ phụ thuộc từ, gồm B1 và thay đổi logit sau phản chiếu, triệt tiêu khi tính A. Chúng vẫn có mặt trong p.

Điểm mới là G W exp(−D). Nếu Lᵢ = Σw p(w|i)y(w), thì W = Σᵢ P(i)Lᵢ và W exp(−D) = exp(Σᵢ P(i) log Lᵢ). Cận vẫn cho phép dùng tên thay thế trong mỗi vị trí. D chỉ đo sự thay đổi của phân bố ủng hộ, không xác định vị trí nào thuộc vật thể. Trung bình hình học và phép phân rã KL đã có tiền lệ trong [phân tích gộp phân bố](https://www.jmlr.org/papers/volume24/23-0041/23-0041.pdf). Điểm cần kiểm chứng ở đây là phần thay đổi vị trí của cùng một cặp ảnh có xác định được lỗi từ vựng hay không.

[Mã tính](../../../tf_sbir/location_change_evidence.py) · [Kiểm tra đẳng thức và hai đầu mút](../../../tests/test_location_change_evidence.py)

## Pilot trên toàn bộ gallery

| Phép thử | Ext-1 mAP / P / trượt | Ext-2 mAP / P / trượt |
|---|---:|---:|
| G W | 76,541 / 80,931 / 56 | 75,905 / 73,413 / 35 |
| G W exp(−D) | 75,773 / 80,080 / 43 | 74,912 / 72,622 / 27 |
| G W exp(−J) | 53,531 / 61,589 / 35 | 48,975 / 45,092 / 8 |
| Gán A của từ khác | 76,284 / 80,274 / 57 | 75,843 / 73,158 / 33 |
| Đổi vị trí riêng theo từ trong A | 74,207 / 78,093 / 30 | 71,896 / 69,825 / 19 |

Hai đối chứng chỉ đổi chỉ số trong A sau khi đọc đặc trưng, giữ nguyên p, y và G. Đối chứng cuối giữ từng bộ giá trị A(i|w), phá tương ứng vị trí giữa các từ và có thể đổi phân bố P. Đổi vị trí còn giảm số trượt nhiều hơn đề xuất. Vì vậy chưa thể quy mức giảm trượt cho sự tương ứng không gian. Trung bình mAP hai split là 75,343 so với mốc 76,223. Không đạt quy tắc chuyển sang chạy đủ truy vấn.

Giữa ứng viên đúng điểm cao nhất và ứng viên sai điểm cao nhất trước can thiệp, D của ảnh đúng **cao hơn** trung bình 0,115 [0,048, 0,188] và 0,050 [−0,032, 0,152] nat. Đây là thống kê có điều kiện trên chính điểm ban đầu. Chênh lệch mAP của nhánh D so với mốc là −0,768 [−2,048, 0,555] / −0,993 [−2,680, 0,617]. Các khoảng 95% bootstrap theo lớp, 5.000 lần, chưa hiệu chỉnh cho nhiều so sánh.

[Pilot Ext-1](results/pilot-sketchy_1.json) · [Ext-2](results/pilot-sketchy_2.json) · [Chạy thử](../../../experiments/location_change_evidence/study.py)

## Kiểm tra làm tròn

Khi trừ toàn bộ J, 19,35% / 26,45% các điểm về đúng 0,5 sau phép đổi thang của bộ chấm. Chấm lại từng truy vấn bằng evaluator gốc và đo phụ thứ hạng trước bước cộng 1. Khi giữ nguyên độ phân giải của thứ tự trước bước này, mAP nhánh J lệch +0,00443 / −0,00046 điểm so với chính thức. Chênh lệch trung bình của nhánh D dưới 0,00015 điểm. Số lượt trượt giữ nguyên ở cả ba cấu hình. Báo cáo chính dùng evaluator gốc. [Mã kiểm tra](../../../experiments/location_change_evidence/precision.py) · [Ext-1](results/precision-sketchy_1.json) · [Ext-2](results/precision-sketchy_2.json)

Kaggle hai T4, seed 42, CLIP ViT-B/32 đóng băng, 32 sketch mỗi lớp, 800 / 672 truy vấn và 17.100 / 12.552 photo kể cả bản sao. Ext-1 mAP@all và P@100, Ext-2 mAP@200 và P@200. Trượt là precision bằng 0. Giữ 601 từ công khai, 4.096 mốc photo seen, k và β đã khóa. Không thêm dữ liệu, không gradient và không thay ảnh. Nhãn chỉ dùng chọn mẫu và đo sau khi tính điểm. Hai split đã dùng thăm dò, không thử TU.

```powershell
python -m experiments.location_change_evidence.verify
python -m pytest -q tests/test_location_change_evidence.py
```
