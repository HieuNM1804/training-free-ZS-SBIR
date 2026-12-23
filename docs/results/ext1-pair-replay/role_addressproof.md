# Thông tin về việc nhiều head cùng đọc một patch bị ẩn ở đâu?

19/12/2026 · `research/shared-competition-readout` trên `4922e206` · Kaggle T4 · Ext‑1 · [Kế hoạch](role_addressproof-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_addressproof.py) · [CPU](../../../experiments/ext1_pair_replay/role_addressproof_report.py) · [Bảng](role_addressproof.txt) · [NPZ](role_addressproof.npz).

Trong block cuối, nếu chỉ quan sát vector thu về từ mỗi head thì không thể xác định duy nhất cách ghép các hàng qua nhiều head. Với $\Pi_h$ là một hoán vị khác nhau cho mỗi head, giữ nguyên cặp key–value,

$$\operatorname{softmax}(q_h K_h^\top\Pi_h^\top)\,\Pi_h V_h=\operatorname{softmax}(q_h K_h^\top)V_h.$$

Ví dụ với hai patch đồng xác suất, head thứ nhất ghi $(1,0)$ và $(-1,0)$, head thứ hai ghi $(0,1)$ và $(0,-1)$. Đảo thứ tự hai hàng của head thứ hai giữ nguyên trung bình và mọi moment riêng của từng head. Hai phần tử ngoài đường chéo của moment tổng khi đọc cùng vị trí đổi từ +1 thành −1. Đã kiểm tra ví dụ này bằng mã. Mọi hàm tất định chỉ nhận tổng attention và residual không đổi sẽ cho cùng kết quả trước và sau hoán vị.

## Đo trên toàn bộ Ext‑1

Ở block 12, giữ token CLS tại vị trí 0. Sắp lại 49 cặp key–value trong từng head theo thứ tự logit của head đó. Các địa chỉ đầu bảng bây giờ cùng chỉ số dù có thể thuộc các patch vật lý khác nhau. Không sửa ảnh, không đổi dữ liệu đầu vào của 11 block trước, không đưa bảng sắp lại vào xếp hạng.

| Miền | Hai head cùng ưu tiên một patch trước sắp, native | Fixed-prefix | Sai lệch tối đa đầu ra native | Fixed-prefix |
|---|---:|---:|---:|---:|
| 14.179 sketch |31,13%|37,15%|3,33 × 10⁻¹⁶|2,50 × 10⁻¹⁶|
| 17.100 photo |26,92%|34,20%|4,44 × 10⁻¹⁶|2,78 × 10⁻¹⁶|

Xác suất tính theo 66 cặp head, dùng patch có trọng số lớn nhất của mỗi head trong 49 patch. Khác với xác suất hai địa chỉ rút theo attention trong [thử nghiệm theo thứ tự](role_jointrank.md). Đo hoán vị ở float64. Đường CLIP gốc float32 khớp từng phần tử với cache ở cả hai cách đọc. Chênh giữa lần tính lại ở float64 và đường gốc dưới 4,48 × 10⁻⁷ trên mọi ảnh.

Kết quả giới hạn ở việc chỉ số hàng chung không được truyền tường minh qua phép lấy trung bình. Bản thân key và value đã chứa thông tin không gian từ các tầng trước. Chưa có bằng chứng rằng hai cách gán địa chỉ trong ví dụ phát sinh từ hai ảnh tự nhiên khác nhau. Đây không phải bằng chứng CLIP hoàn toàn quên vị trí, cũng chưa xác định được phần mAP mất do cơ chế này.

## Phạm vi mới

Bất biến đối với hoán vị thứ tự key–value đã có tiền lệ trong [Wang et al.](https://arxiv.org/abs/2510.21270) và liên hệ với [Xu et al., CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Xu_Permutation_Equivariance_of_Transformers_and_Its_Applications_CVPR_2024_paper.html). Tách đóng góp head và patch có trong [Gandelsman et al.](https://arxiv.org/abs/2310.05916) và [TraceCLIP](https://arxiv.org/abs/2607.26107). [ClearCLIP](https://arxiv.org/abs/2407.12442) xét tác động của residual đối với suy luận dày đặc. [Is CLIP Cross-Eyed?](https://arxiv.org/abs/2604.05971) khảo sát thiên lệch trung tâm và phân bổ attention. Ở đây phép thử riêng cho SBIR là cố định phân phối của từng head, thay quan hệ giữa các địa chỉ khi tính moment, rồi đo cả xếp hạng theo lớp lẫn phân biệt ảnh nguồn. Kết quả này chưa đủ để nhận tính mới ở mức phương pháp chính.
