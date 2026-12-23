# MLP cuối thay đổi từ nào được ưu tiên

18/12/2026 · `research/word-order-intervention` và `research/constrained-word-order` dựa trên `4922e206` · Kaggle Tesla T4 · Sketchy Ext‑1 phát triển. Giữ 14.179 sketch, 17.100 photo kể cả bản trùng, CLIP ViT‑B/32 và hai prompt. Không dùng nhãn khi tạo descriptor. Khoảng 95% bootstrap ghép 25 lớp, 5.000 lần, seed 42. Đây là phân tích trên tập phát triển, chưa hiệu chỉnh cho số giả thuyết đã xét.

**Thứ tự ưu tiên từ giải thích 3,258 trong 4,303 điểm thay đổi giữa hai vị trí đọc CLS của cùng phương pháp z.** Đây là phân rã bên trong z. Không cộng mức này vào điểm của z.

Với mỗi nhóm từ, phân phối được xác định bởi thứ tự các từ, dãy xác suất có điều kiện đã sắp giảm dần và tổng khối lượng nhóm. Lấy từng yếu tố từ trước hoặc sau MLP của cùng ảnh. Can thiệp đồng thời ở hai miền, giữ đầu đọc z. Đo cả tám trường hợp, lấy trung bình đóng góp biên trên sáu thứ tự thay. Tổng đóng góp khớp thay đổi AP từng lớp.

| Thành phần | Δ mAP@all [CI95] | Δ mAP@200 [CI95] |
|---|---:|---:|
| Thứ tự từ trong nhóm |+3,258 [1,355, 5,260]|+3,148 [1,146, 5,365]|
| Dãy xác suất có điều kiện |+1,053 [−0,062, 2,571]|+0,444 [−0,640, 1,988]|
| Khối lượng nhóm |−0,008 [−1,689, 1,540]|−0,582 [−2,191, 0,892]|

Tác dụng của thứ tự vượt tổng hai thành phần còn lại 2,213 [0,403, 4,213] điểm. Trong cả bốn bối cảnh giữ hai yếu tố kia cố định, thay thứ tự đều có cận dưới dương ở hai độ sâu. 17/25 lớp tăng đồng thời ở hai độ sâu nếu xét đóng góp trung bình. Nhóm 601 tên đóng góp 2,277 [0,486, 4,200], nhóm 32.520 từ đóng góp 0,980 [0,427, 1,663]. Chênh lệch hai nhóm chưa rõ. Tám phép bổ sung này chỉ tách phần thứ tự, không chọn cấu hình mới.

## MVP giữ nguyên từng mức xác suất

Xét logit trước và sau MLP là L₀, L₁. Mục tiêu dự đoán cho một bước bằng bước vừa rồi là softmax(2L₁ − L₀ + log μ). Chỉ cho phép hoán vị các xác suất sau MLP trong từng nhóm. Tối thiểu hóa KL đến phân bố mục tiêu tương đương tối đa hóa tích vô hướng với logit mục tiêu vì entropy và tổng xác suất nhóm cố định. Theo bất đẳng thức sắp xếp, gán các mức xác suất theo thứ tự logit mục tiêu là nghiệm. Dùng lại cùng ánh xạ z và một tích vô hướng. Kiểm tra bảo toàn mọi giá trị đã sắp xếp và đối chiếu z nguyên bản trên từng lớp.

| Cách đọc | mAP | mAP@200 phụ | Δ mAP so với z [CI95] |
|---|---:|---:|---:|
| z |78,014|81,106| |
| Ngoại suy tự do |56,028|61,864|−21,986 [−27,103, −16,859]|
| Ngoại suy giữ xác suất |65,776|69,780|−12,238 [−15,729, −8,870]|

Loại MVP. Giữ mức xác suất khôi phục 9,748 điểm so với ngoại suy tự do nhưng vẫn kém z ở 24/25 lớp. Kết quả không ủng hộ giả thuyết rằng thứ tự từ tiếp tục cải thiện khi đi thêm một bước cùng hướng. Không dò bước ngắn hơn.

## Tái lập

- Ba yếu tố [kế hoạch](role_spectrum-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_spectrum.py) · [CPU](../../../experiments/ext1_pair_replay/role_spectrum_report.py) · [số liệu](role_spectrum.npz) · [bảng](role_spectrum.txt)
- Tách nhóm [kế hoạch](role_vocaborder-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_vocaborder.py) · [CPU](../../../experiments/ext1_pair_replay/role_vocaborder_report.py) · [số liệu](role_vocaborder.npz) · [bảng](role_vocaborder.txt)
- MVP [kế hoạch](role_transportstep-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_transportstep.py) · [CPU](../../../experiments/ext1_pair_replay/role_transportstep_report.py) · [số liệu](role_transportstep.npz) · [bảng](role_transportstep.txt)

## Đối chiếu nguồn và giới hạn

- [Johnson và cộng sự, ICLR 2023](https://arxiv.org/abs/2210.01883) đưa ra kernel cho cặp dương. Công thức posterior chia căn prior đã có tiền lệ. Xem [nguồn của z](refine_measure.md).
- [Boizard và cộng sự, ULD](https://arxiv.org/abs/2402.12030) so phân phối đã sắp xếp giữa các bộ tách từ. [Sun và cộng sự, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Sun_Logit_Standardization_in_Knowledge_Distillation_CVPR_2024_paper.html) tách thang logit trong chưng cất. Ở đây chỉ dùng phép đổi thành phần để phân tích cùng một CLIP, không huấn luyện. Dẫn bản arXiv của ULD vì chưa xác minh được thông tin nơi công bố trong kế hoạch.
- [Chuang và cộng sự, DoLa, ICLR 2024](https://arxiv.org/abs/2309.03883) khai thác chênh lệch giữa các tầng trong giải mã. MVP dùng một bước tại MLP cuối và bảo toàn các mức xác suất. Đó là đối chứng bị bác bỏ. Chưa có tuyên bố ưu tiên về tính mới.
- Đối chứng [trừ đáp ứng mặc định](role_wordbias.md) dựa trên [Zhao và cộng sự](https://proceedings.mlr.press/v139/zhao21c.html). [Hình học block cuối](role_geometry.md) dùng CKA từ [Kornblith và cộng sự](https://proceedings.mlr.press/v97/kornblith19a.html).

[Kiểm tra từ đầu và từ điển khuyết](role_wordpart.md) dùng role_wordfold, role_wordpart và role_conditioned.

[Thứ tự từ của từng miền](role_orderdomains.md). Chạy role_orderdomains rồi role_orderdomains_report.
