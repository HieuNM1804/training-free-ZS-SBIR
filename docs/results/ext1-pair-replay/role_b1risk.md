# Khi cả ba ảnh ưu tiên đúng trên hai tên, vì sao truy hồi vẫn sai?

22/12/2026 · `research/b1-risk-weighted-witness` trên `4922e206` · Ext‑1 phát triển · Hai Tesla T4 · [Thiết kế 1](role_b1risk-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_b1risk.py) · [W₀](../../../experiments/ext1_pair_replay/role_b1risk_w.py) · [Kiểm thử](../../../experiments/ext1_pair_replay/check_role_risk.py) · [Thống kê](../../../experiments/ext1_pair_replay/role_b1risk_report.py) · [Bảng](role_b1risk.txt) · [B1](role_b1risk.npz) · [W₀](role_b1risk_w.npz).

**Đánh giá mọi cặp lớp như nhau che mất độ khó của những cặp làm tụt AP. Tuy nhiên, kể cả trên các lỗi thực, có một nhóm lớn mà cả sketch lẫn photo đều ưu tiên đúng tên trong phép đo hai lựa chọn.** Nhãn dùng để chỉ ra hai tên cần đo, nên hiện tượng này không cho phép chọn cặp tên đúng khi truy hồi.

## Tính đúng phần mất AP

Giữ thứ tự B1 gốc và W₀ trên đủ 14.179 sketch và 17.100 photo gồm các bản trùng. Mỗi ảnh sai b xếp trên một ảnh đúng a nhận một phần mất bằng 1/(số ảnh đúng × hạng của a). Mỗi lần đảo nhận đúng hạng theo evaluator, kể cả hòa. Tổng phần mất bằng 1−AP, sai số lớn nhất dưới 1,95 × 10⁻⁷. Cả hai đầu đọc khớp từng AP gốc.

Sau khi chấm, chia ngẫu nhiên 2.500 nguồn có cặp thành bốn phần 25 nguồn mỗi lớp. Trong từng phần, đo chất lượng từng tên đơn lẻ trên photo. Với lớp đúng và lớp gây nhầm, gọi i,j là hai tên cho AP đơn tốt nhất của từng lớp. Một bộ ba q,a,b dùng tất cả phần không chứa ID nguồn của ba ảnh, chia đều phần mất qua các phần hợp lệ. Có tối thiểu một phần như vậy. Không gộp hay xóa bản sao. Việc tách theo ID không đảm bảo hai bản sao mang ID khác nhau rơi cùng một phần. Đây là phép kiểm tra biết nhãn sau chấm trên Ext‑1, không phải dữ liệu độc lập để tuyên bố điểm mới.

Q là sketch đặt i trên j. P là photo đúng đặt i trên j. N là photo sai đặt j trên i. Hòa không tính là thắng. Với B1, dùng logit phía sketch và đáp ứng tuyến tính Ag trên photo. Với W₀, dùng logit sketch và xác suất photo. Thứ tự phân nhóm dưới đây cố định trước khi đo. Đơn vị là điểm mAP@all mất, trong ngoặc là phần trăm tổng mất.

| Trạng thái | B1 | W₀ |
|---|---:|---:|
| Q không thắng |11,828 (37,91%)|12,893 (50,74%)|
| Q thắng và P hoặc N không thắng |1,995 (6,40%)|1,841 (7,24%)|
| Q, P, N đều thắng |17,374 (55,69%)|10,679 (42,02%)|
| Tổng mất |31,197|25,413|

CI95 cho phần Q không thắng là [28,02%, 48,51%] và [40,80%, 59,26%]. Không đạt giả thuyết chiếm hơn nửa ở cả hai. Không điều kiện lên Q, phần mất có ít nhất một photo không thắng là 8,83% và 10,61%. Khi ba phía đều thắng, nếu chỉ xét hai tọa độ với xác suất chuẩn hóa riêng trong cặp, tích vô hướng sẽ xếp a trước b. Đây là phản thực biết lớp và đối thủ.

## Khoảng cách giữa cặp thường và cặp có ảnh hưởng thứ hạng

Ở mỗi sketch, đo tỷ lệ chênh logit i trừ j cao hơn trên sketch của đối thủ ở ngoài phần chọn tên. Cân đều nguồn đối thủ và tính nửa khi hòa. Lấy trung bình đều lớp hoặc theo phần mất AP của chính truy vấn và lớp đối thủ. AUC × 100 dùng bốn phần và đối thủ đã nêu nên có khác biệt nhỏ so với [phép đo hai nửa](role_b1auc.md).

| Cách tính | B1 | W₀ |
|---|---:|---:|
| Cân đều lớp |99,273|99,261|
| Theo phần mất AP |96,091|93,893|
| Mức giảm [CI95] |3,182 [2,552, 3,876]|5,367 [4,375, 6,320]|
| Theo phần mất AP ở nhóm Q không thắng |92,506|90,098|

Mức AUC cao trong nhóm Q không thắng là có thể. Sketch có thể ưu tiên j hơn i nhưng chênh lệch vẫn nhỏ hơn chênh lệch ở sketch lớp j. Không quy toàn bộ phần giảm AP cho một độ lệch chung.

## Tác dụng của 599 tọa độ ngoài cặp

[Thiết kế 2](role_b1duel-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_b1duel.py) · [W₀](../../../experiments/ext1_pair_replay/role_b1duel_w.py) · [Kiểm thử](../../../experiments/ext1_pair_replay/check_role_duel.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_b1duel_report.py) · [Bảng](role_b1duel.txt) · [Dữ liệu B1](role_b1duel.npz) · [Dữ liệu W₀](role_b1duel_w.npz).

Gọi Δr = r(a)−r(b) và p là phân bố sketch. Bỏ mẫu số dương cố định của B1 khi xét dấu. Trong nhóm Q, P, N cùng thắng, chênh đúng trừ sai có dạng

$$
K+C+M=p^T\Delta r,\quad
K=(p_i-p_j)(\Delta r_i-\Delta r_j)/2,\quad
C=(p_i+p_j)(\Delta r_i+\Delta r_j)/2,\quad
M=\sum_{k\notin\{i,j\}}p_k\Delta r_k.
$$

K luôn dương ở nhóm này. C là tác dụng của mức chung trên cặp tên, còn M là tổng ngoài cặp. Phân loại theo thành phần nào đủ đổi dấu nếu gắn riêng vào K. Từ đây dùng ước lượng sau xếp hạng, 512 mẫu có hoàn lại mỗi sketch theo đúng tỷ lệ mất AP, 7.259.648 lượt mỗi đầu đọc. Không lấy mẫu khi chấm điểm.

| Điều kiện trong nhóm ba phía cùng thắng | B1, điểm mất | W₀, điểm mất |
|---|---:|---:|
| Chỉ C đủ |0,879|1,897|
| Chỉ M đủ |12,576|6,812|
| Thành phần nào cũng đủ |2,607|1,519|
| Phải có cả hai |1,311|0,457|
| Không đảo nghiêm trong số thực |0,00003|0,00020|

Chỉ M đủ chiếm 72,39% [64,27%, 80,07%] ở B1 và 63,75% [56,15%, 72,04%] ở W₀ trong nhóm ba phía cùng thắng. Phần chỉ M đủ trừ phần chỉ C đủ bằng +11,697 [9,040, 14,760] và +4,915 [3,719, 6,200] điểm, dương tương ứng 25 và 24 lớp. Ở các lỗi chỉ M đủ, **có ít nhất một tên ngoài cặp tự nó lật được K+C** ở 82,86% [76,29%, 89,23%] và 80,13% [71,86%, 87,64%] phần mất. [Kiểm tra chỉ báo không biết nhãn](role_b1witness-plan.md) phân biệt điều này với việc một tên cụ thể có cần cho lần đảo hạng hay không.

Sai lệch ước lượng nhóm ba phía cùng thắng so với tổng chính xác là −0,00210 điểm ở B1 và +0,00578 ở W₀. Cận Hoeffding 95% riêng lẻ cho số điểm mAP của từng nhóm là ±0,0239 và ±0,0214 khi cố định dữ liệu. Với hiệu M trừ C cận gấp đôi. Các CI trong bảng và nhận xét dùng bootstrap 25 cụm lớp truy vấn, 5.000 lần seed 42, giữ gallery và các nguồn đối chiếu cố định. Không hiệu chỉnh cho quá trình tìm kiếm giả thuyết. Một phần phí AP lớn không tương đương phần mAP sẽ lấy lại được khi thay đổi phương pháp.
