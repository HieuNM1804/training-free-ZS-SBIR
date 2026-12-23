# Hai lần đảo chiều của độ phân tán trong CLIP

19/12/2026 · Sketchy Ext‑1 phát triển · `research/spatial-write-coupling` trên `4922e206` · ViT‑B/32 · Kaggle T4. [Thiết kế 12 block](role_bindingdepth-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_bindingdepth.py) · [CPU](../../../experiments/ext1_pair_replay/role_bindingdepth_report.py) · [Bảng](role_bindingdepth.txt) · [NPZ](role_bindingdepth.npz).

**Trong 25 lớp, một patch ảnh chụp và một patch bản vẽ có phân bố độ dài và hướng khác nhau. Độ phân tán theo vị trí đổi dấu chênh lệch giữa hai miền ngay tại ln_pre. Đến đầu đọc cuối, mức ưu tiên theo hướng query cố định lại đảo dấu so với phép đo trên toàn bộ kênh.** Phát hiện thứ hai được đo ở [fixed-prefix](role_readspread.md). Hai hiện tượng trong phép đo này không tự động gây mất AP.

## Giao thức

Tính từng ảnh độc lập. Đối với so sánh ghép cặp, lấy trung bình qua các bản vẽ của từng ảnh nguồn, trung bình đều 100 nguồn trong lớp rồi 25 lớp. Tính thêm trên 17.100 photo để kiểm tra độ nhạy khi có tập mở rộng. Không bỏ bản trùng. Cột chênh là photo nguồn trừ sketch. Khoảng 95% dùng 5.000 mẫu bootstrap cụm lớp, seed 42. Mỗi block đo đều 12 head. Block 11 là phép thử chính, các block khác để mô tả. 14.179 sketch và 17.100 photo khớp từng phần tử CLS cuối của lần trích xuất đã lưu.

## Từ patch embedding tới ln_pre

[Kế hoạch](role_inputradius-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_inputradius.py) · [CPU](../../../experiments/ext1_pair_replay/role_inputradius_report.py) · [Bảng](role_inputradius.txt) · [NPZ](role_inputradius.npz).

Gọi $v(x)=\frac1n\sum_i\|x_i-\bar x\|^2$, n = 49. Sau phép chập, cộng vị trí rồi trừ trung bình theo kênh của từng patch, đặt $x_i=r_i u_i$ với u có độ dài 1. Dùng đẳng thức

$$v(x)=\operatorname{Var}(r)+\tfrac12\mathbb E_{i,j}r_i r_j\|u_i-u_j\|^2.$$

Dữ liệu không có patch bán kính 0. Dựng lại trực tiếp bằng mọi cặp ô, sai số dưới 2,73 × 10⁻¹². Trung bình phần bán kính là 689,96 ở sketch và 109,65 ở photo nguồn. Phần chứa hướng và trọng số bán kính là 904,40 và 613,75. Nếu thay tích hai bán kính bằng bình phương trung bình bán kính chỉ để phân rã thì phần này trở thành 571,40 và 594,37. Phần hiệp phương sai còn lại là 333,00 và 19,39. Tức khác biệt đến từ **độ dài thay đổi nhiều và tập trung đúng vào những cặp có hướng khác nhau**. Phương sai bán kính chiếm 66,6% chênh lệch hai trung bình v(x), không phải tỷ lệ mAP bị mất.

| Vị trí | v sketch | v photo nguồn | Δ trung bình log v [CI95] |
|---|---:|---:|---:|
| conv1 cộng vị trí |1594,74|726,19|−0,830 [−0,964, −0,693]|
| Trừ trung bình kênh |1594,36|723,41|−0,834 [−0,969, −0,697]|
| Chia độ lệch chuẩn, trước gain ln_pre |321,13|654,62|+0,755 [0,681, 0,830]|
| Sau gain ln_pre |12,53|27,61|+0,810 [0,748, 0,871]|
| Sau ln₁ block 1 |203,24|327,01|+0,486 [0,443, 0,529]|

Cả 25 lớp đều đảo dấu tại phép chia độ lệch chuẩn, trước attention đầu tiên. Tác động của epsilon lên chênh log v chỉ −0,000016. Độ phân tán theo hướng đơn vị v(u) là 0,418 so với 0,852. Phép chuẩn hóa làm lộ khác biệt theo hướng đã có trong token. Chưa thể quy khác biệt đó cho một thuộc tính pixel cụ thể. Không đồng nhất mất bán kính trong phép đọc trực tiếp với mất toàn bộ thông tin liên quan trong mô hình.

## Quan hệ giữa các patch trong 12 block

Lấy bảng attention sau softmax giới hạn ở 49 hàng và cột patch, chuẩn hóa tổng về 1. I là thông tin tương hỗ giữa chỉ số nhận và chỉ số phát trong bảng của một head. Đây là chỉ số phụ thuộc thống kê nội bộ, đơn vị nat.

| Block | I sketch | I photo nguồn | I mọi photo | Δ nguồn [CI95] | Số lớp Δ dương |
|---|---:|---:|---:|---:|---:|
|1|0,267|0,651|0,651|0,384 [0,355, 0,412]|25|
|2|0,485|0,852|0,924|0,368 [0,341, 0,393]|25|
|3|0,817|1,218|1,227|0,401 [0,373, 0,429]|25|
|4|0,952|1,281|1,286|0,329 [0,306, 0,352]|25|
|5|1,232|1,467|1,480|0,235 [0,214, 0,258]|25|
|6|0,600|0,800|0,818|0,200 [0,174, 0,227]|25|
|7|0,509|0,655|0,666|0,146 [0,121, 0,171]|25|
|8|0,463|0,717|0,743|0,254 [0,221, 0,289]|25|
|9|0,344|0,532|0,545|0,188 [0,149, 0,229]|24|
|10|0,230|0,458|0,470|0,229 [0,194, 0,264]|25|
|11|0,143|0,417|0,386|0,274 [0,245, 0,305]|25|
|12|0,069|0,147|0,138|0,078 [0,069, 0,088]|25|

Ở block 11, chênh I là +0,274 khi cân theo nguồn và +0,244 khi thay bằng mọi ảnh cân theo lớp. Không cân theo nguồn/lớp cho 0,143 và 0,383, đúng bằng kết quả [can thiệp giữ phân phối biên](role_writebind.md). Tỷ số hai trung bình khi ghép nguồn là 2,92. Không dùng con số này làm hệ số hiệu chỉnh.

## Tách ảnh hưởng độ phân tán và hướng

Với X sau ln₁, đặt H là phép trừ trung bình vị trí, L = QKᵀ/8 và $E=\|HLH\|_F^2/49^2$. Vì log softmax khác logit một hằng số mỗi hàng, H log(A) H = HLH. Gọi $C_Q,C_K$ là ma trận hiệp phương sai theo vị trí, $g=\operatorname{tr}(C_Q C_K)/[v(Q)v(K)]$. Khi đó

$$\log E=2\log v(X)+\log[v(Q)/v(X)]+\log[v(K)/v(X)]+\log g-\log64.$$

| Thành phần ở block 11 | Δ nguồn [CI95] |
|---|---:|
| log E |+1,253 [1,160, 1,341]|
| 2 log v(X) |+0,913 [0,839, 0,991]|
| log v(Q)/v(X), lấy log của tỷ số |+0,084 [0,072, 0,095]|
| log v(K)/v(X), lấy log của tỷ số |+0,003 [−0,003, 0,010]|
| log g |+0,253 [0,209, 0,301]|
| Phần dư log(I/E) |−0,072 [−0,125, −0,018]|

Độ phân tán token chiếm 72,8% của Δ log E trong phép phân rã. Khi trừ riêng thành phần này, độ lớn chênh giảm ở mọi lớp tại block 10–12 nhưng tăng ở mọi lớp tại block 4–5. Không có cơ sở áp cùng một phép chuẩn hóa cho toàn mạng. [Đối chứng giữ biên](role_writebind.md) không cho bằng chứng rằng xóa liên hệ giữa các patch ở block 11 cải thiện đáng kể mAP.

## Đối chiếu

[Dual PatchNorm](https://arxiv.org/abs/2302.01327) nghiên cứu kiến trúc chuẩn hóa quanh patch embedding. [ClearCLIP](https://arxiv.org/abs/2407.12442) thay đổi residual và attention cuối để phân đoạn. [Is CLIP Cross-Eyed?](https://arxiv.org/abs/2604.05971) xem xét thiên lệch trung tâm khi tổng hợp thông tin. [ELPO](https://arxiv.org/abs/2612.08331) phân tích tính đối xứng và định hướng của các tương tác QK. Công việc ở đây đo riêng sự đảo chiều của biến thiên theo vị trí, hướng chiếu và tác động lên retrieval đối với cùng nội dung sketch–photo. Các đẳng thức phương sai và năng lượng là công cụ chuẩn. Chưa có bằng chứng đây là nguyên nhân chính của thất bại trên bộ dữ liệu khác.
