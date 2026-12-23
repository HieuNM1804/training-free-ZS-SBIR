# Cùng hướng vector, khác thứ hạng photo

Sketchy Ext‑1 phát triển · 18/12/2026 · research/lexical-refinement-invariance trên e04f01ef · Tesla T4. [Thử nghiệm gốc](refine_measure.md) · [Kế hoạch đối chứng](refine_audit-plan.md) · [B1 mở rộng](../../../experiments/ext1_pair_replay/refine_baseline.py) · [Kết quả B1](refine_baseline.npz) · [Các đối chứng còn lại](../../../experiments/ext1_pair_replay/refine_audit.py) · [Dữ liệu](refine_audit.npz) · [CPU](../../../experiments/ext1_pair_replay/refine_audit_report.py) · [Bảng số](refine_audit.txt)

**Điểm chính.** Khi bỏ riêng độ dài L1 của từng vector và giữ nguyên hướng, mAP giảm từ **78,014 xuống 74,594**. Không một ảnh nào trong số 31.279 ảnh đổi từ đứng đầu. Khoảng cách góc giữa bất kỳ hai vector nào cũng giữ nguyên trong số thực. Thứ hạng vẫn thay đổi mạnh do dùng tích vô hướng. Giải thích toàn bộ hiệu ứng bằng thu hẹp khoảng cách góc sketch–photo sẽ sai đối với đối chứng này.

| Chế độ | mAP | P@100 | Ứng viên trừ đối chứng, CI95 | Số lớp tăng |
|---|---:|---:|---:|---:|
| B1 gốc |68,803|73,711|+9,211 [5,612, 13,245]|22/25|
| B1 trên hợp, giữ k=601 |65,637|70,461|+12,377 [8,347, 16,947]|24/25|
| B1 trên hợp, giữ tất cả |63,137|69,667|+14,877 [10,744, 19,536]|24/25|
| W0 gốc |74,587|76,090|+3,426 [0,192, 7,616]|16/25|
| Cùng hướng và chuẩn L1 |74,594|78,591|+3,420 [1,699, 5,299]|18/25|
| Hoán vị prior seed 42 |73,216|79,123|+4,798 [2,143, 7,332]|19/25|
| Ứng viên |78,014|80,176| | |

B1 giữ nguyên β=30, các tham số SVD và phép chiếu. Kết quả ở bảng 601 tên gốc tái lập từng truy vấn, giữ làm mốc B1 vì mạnh nhất. Không chọn k theo mAP. Thử nghiệm đảo prior chỉ có một hoán vị. Trường hợp cực đoan nhất do hòa điểm vẫn cho hiệu +3,405 [1,685, 5,280] với đối chứng cùng hướng. Bootstrap 25 lớp 5.000 lần, ghép theo truy vấn, seed 42, không đổi gallery và không hiệu chỉnh sau khám phá.

## Một hệ số photo giải thích chênh lệch với chuẩn L1

Với một ảnh x, đặt $h_x=z_x/\|z_x\|_1=\mathrm{softmax}(\ell_x+\tfrac12\log\mu)$, $H_x=\sum_{w\in O}h_x(w)$, $r=\sqrt{32520/601}$. Vì $\sum_w p_x(w)=1$,

$$a_x=\|z_x\|_1=\frac{1}{1+(r-1)H_x},\qquad z_q^\top z_g=a_q a_g\, h_q^\top h_g.$$

Với một sketch cố định, $a_q$ là hằng. Một photo dồn nhiều khối lượng vào 601 từ gốc sẽ bị giảm tương đối trước mọi sketch. Đây là một giới hạn quan trọng. Hiệu ứng có thể xuất hiện ngay cả khi không sửa được cách CLIP đọc cấu trúc nét. Không bổ sung hệ số này vào pipeline, nó đã được suy ra từ định nghĩa của z. Kết quả giải thích chênh với h. Không dùng nó để quy toàn bộ chênh với B1 hay W0 cho cùng một nguyên nhân.

[Kế hoạch phân rã](refine_scale-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/refine_scale.py) · [Đầu ra](refine_scale.npz) · [Mã CPU](../../../experiments/ext1_pair_replay/refine_scale_report.py) · [Bảng theo lớp](refine_scale.txt)

Kiểm tra đại số trên mọi ảnh, sai số tối đa 3,58 × 10⁻⁷. Sau khi chốt descriptor, tách log a của photo thành trung bình theo lớp M và chênh trong lớp D. Với mỗi thành phần, tính chênh AP trung bình khi thay nó đầu tiên và khi thay cuối cùng. Hai trạng thái trung gian dùng nhãn chỉ cho phân tích.

| Nhóm truy vấn theo W0 | Tổng | M | D | M − D, CI95 |
|---|---:|---:|---:|---:|
|Tất cả|+3,420|+1,738|+1,682|+0,056 [−2,034, 2,194]|
|17 lớp trùng từ phổ biến nhất|+1,659|−0,250|+1,909|−2,159 [−4,178, −0,193]|
|8 lớp lệch|+7,211|+6,017|+1,194|+4,823 [1,194, 8,406]|

**Hai nhóm có cơ chế trội khác nhau.** Trong nhóm lệch, sự khác nhau của hệ số giữa các lớp giải thích phần lớn mức tăng. Trong nhóm khớp, tăng chủ yếu nhờ thay đổi tương đối giữa từng photo. Trên toàn tập D dương ở 25/25 lớp với CI [1,351, 2,039]. M dương ở 14/25 lớp với CI [−0,126, 3,710]. Chưa thể kết luận M hay D chi phối toàn tập. Phần D vẫn được đo bằng AP theo lớp, trong đó photo có thể giúp nhờ bị giảm khi là ảnh âm cho lớp khác. D không đo riêng tìm instance.

Trong phép tính chẩn đoán, hai đầu mAP lệch lần lượt 0,000054 và 0,000102 điểm so với evaluator. Tính bằng tích của vector float32, rồi chuyển sang double và sắp trực tiếp. Có 73 và 5 truy vấn vượt cận hòa hơn 4 × 10⁻⁷ AP trên thang 0–1, mức vượt lớn nhất 0,0044 và 0,00084 điểm trên 100. Bảng chính dùng evaluator gốc.

## Phân biệt ảnh nguồn

Mỗi ảnh nguồn có trọng số bằng nhau. Đo xác suất ảnh thật dùng để vẽ sketch đứng cao hơn một ảnh trong 99 nguồn còn lại cùng lớp. Mỗi cặp hòa tính nửa điểm. Dùng nguyên điểm, không dùng ID nguồn khi tạo đặc trưng.

| Mốc | Tỷ lệ thắng 99 nguồn khác | Ứng viên trừ mốc, điểm phần trăm |
|---|---:|---:|
| W0 |54,712%|+0,210 [−0,474, 1,085]|
| Cùng hướng chuẩn L1 |53,920%|+1,003 [0,602, 1,445]|
| Hoán vị prior |55,249%|−0,326 [−1,086, 0,510]|
| Ứng viên |54,923%| |

Kết quả chỉ ủng hộ cải thiện tìm nguồn so với h. Chưa thấy cải thiện đáng tin so với W0. Tần suất cùng từ đầu trên cặp đúng, cân theo truy vấn, giảm từ 34,481% ở W0 xuống 27,330% ở cả h và z. Trên cặp sai, giảm từ 0,123% xuống 0,063%. Hai cách đo độ trùng từ cho cùng kết quả ở h và z dù mAP khác 3,42 điểm.

[Phân tích tiếp theo](refine_side.md) cho thấy 1,311 trong 1,682 điểm của D đến từ tác động lên ảnh sai.
