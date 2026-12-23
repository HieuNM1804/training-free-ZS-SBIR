# Tín hiệu dự báo từ một photo

[Kế hoạch](mass_self-plan.md) · [Mã T4](../../../experiments/ext1_pair_replay/mass_self.py) · [Dữ liệu](mass_self.npz) · [CPU](../../../experiments/ext1_pair_replay/mass_self_report.py) · [Kết quả](mass_self.txt)

17/12/2026, `research/conditional-patch-moment`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Kaggle Tesla T4 và CPU. Chỉ Ext‑1 phát triển. Tính cho từng photo p mức thay đổi điểm của nó với chính nó h(p)=s(C_p,p)−s(B_p,p), theo [phân rã hạng một](mass_schur.md). Đầu đọc photo trong retrieval vẫn giữ nguyên. Sau khi chấm mới xét hai ứng viên là nguồn của hai bản vẽ cùng lớp. Chỉ dùng h để phân tích. Không hiệu chỉnh điểm bằng h.

Trên 123.750 cặp, ảnh có h cao hơn được chọn 63,865% ở B và 64,944% ở C bởi bản vẽ từ hai nguồn, tăng 1,079 [0,785, 1,420] điểm phần trăm. Với 98 nguồn còn lại tăng 1,040 [0,753, 1,357]. Khoảng 95% ghép 25 lớp, 5.000 mẫu seed 42. Đây là thay đổi xác suất chọn photo dự đoán, không phải tăng mAP hay tỷ lệ chọn đúng.

## Đối chứng ưu tiên có sẵn

[Ghép riêng](mass_match-plan.md) · [Mã](../../../experiments/ext1_pair_replay/mass_match_report.py) · [Kết quả](mass_match.txt) · [Ghép đồng thời](mass_joint-plan.md) · [Mã](../../../experiments/ext1_pair_replay/mass_joint_report.py) · [Kết quả](mass_joint.txt)

Ghép chính xác bốn số phiếu từ hai nguồn vẫn lệch ở 98 nguồn khác. Ghép thêm theo khoảng cách tối thiểu có 63.268 lượt ghép định hướng với chênh tuyệt đối trung bình ở nhóm ngoài là 6,095 điểm phần trăm. Trên 53.372 liên kết kề trong vùng hỗ trợ chung và hai cặp không chung nguồn, nửa chênh mức thay đổi là +0,690 [0,405, 1,018] cho hai nguồn và +0,574 [0,293, 0,886] cho nhóm ngoài. Nửa chênh ban đầu còn −0,068 ở nhóm ngoài. Các liên kết có thể dùng lại cặp. Ghép này chưa khống chế biên cosine ban đầu nên chưa đủ chứng minh quan hệ nhân quả.
