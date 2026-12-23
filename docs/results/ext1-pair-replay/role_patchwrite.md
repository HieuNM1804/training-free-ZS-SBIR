# Bỏ cập nhật chung từ MLP 11 làm tăng chênh giữa hai bản cùng nguồn

22/12/2026 · [Thiết kế](role_patchwrite-plan.md) · [GPU 0](../../../experiments/ext1_pair_replay/role_bpatchwrite.py) · [GPU 1](../../../experiments/ext1_pair_replay/role_npatchwrite.py) · [CPU](../../../experiments/ext1_pair_replay/role_patchwrite_report.py) · [Bảng đủ](role_patchwrite.txt).

**Loại M.** Ext‑1 phát triển, 14.179 sketch, 17.100 photo kể cả các bản trùng. Giữ nguyên cả hai decoder và attention. Chỉ thay value patch của sketch tại block 12. Trên hai GPU, sai số tuyệt đối tái dựng tối đa dưới 0,000003 và AP gốc khớp từng truy vấn. Bootstrap ghép 25 lớp, 5.000 lần seed 42.

| Cập nhật từ MLP 11 | B1 @all | B1 @200 | Z @all | Z @200 |
|---|---:|---:|---:|---:|
| Gốc A |68,80|74,32|75,10|81,01|
| Bỏ trung bình M |68,04|73,26|73,78|79,02|
| Bỏ phần khác nhau D |67,80|73,35|74,29|80,65|
| Bỏ cả hai F |66,54|71,64|72,19|77,84|

Chênh mAP M−A là −0,76 [−2,02, 0,54] ở B1 và −1,32 [−2,62, −0,10] ở Z. Trên [35.852 cặp](role_pairplace.md), M tăng cách biệt dễ trừ khó 0,43 [0,11, 0,76] và 0,35 [0,03, 0,66]. Phần chung có ích tương đối nhiều hơn cho bản khó với cả hai từ điển. Kết quả không xác định nguyên nhân do nét vẽ, độ chi tiết hay sai lệch ngữ nghĩa. Không tuning, không mở tập khác.
