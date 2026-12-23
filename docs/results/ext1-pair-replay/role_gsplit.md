# Phân biệt ảnh nguồn và truy hồi theo lớp sau can thiệp γ

23/12/2026 · Ext‑1 phát triển · `research/affine-temperature-cause` trên `4922e206` · [Entropy](role_gentropy.md) · [Kế hoạch ghép](role_gpair-plan.md) · [Tách đối thủ](role_gsplit-plan.md) · [Đóng góp AP](role_gaparts-plan.md) · [Nguồn](role_gsplit.txt) · [AP](role_gaparts.txt) · [Kiểm tra nguồn](../../../experiments/ext1_pair_replay/role_gsplit_report.py) · [Kiểm tra AP](../../../experiments/ext1_pair_replay/role_gaparts_report.py)

CLIP ViT-B/32 đóng băng, 14.179 sketch và 17.100 photo giữ nguyên, cả hai T4. Sau khi chấm, tách 2.500 ảnh có liên kết nguồn trong tập truy vấn và 14.600 ảnh còn lại. So tỷ lệ thắng ảnh nguồn khi bỏ γ riêng photo trừ khi bỏ γ riêng sketch, đơn vị điểm phần trăm, bootstrap ghép 25 lớp 5.000 lượt seed 42.

| Hệ | Mọi đối thủ | Có liên kết | Không liên kết | Ghép hai sketch cùng lớp khác nguồn |
|---|---:|---:|---:|---:|
| B1 |+1,061|+0,075 [−0,035 đến 0,176]|+1,226 [0,795 đến 1,655]|+0,379 [0,227 đến 0,545]|
| Z |+1,655|−0,246 [−0,434 đến −0,085]|+1,966 [1,218 đến 2,748]|−0,156 [−0,359 đến 0,029]|

Phép ghép lấy tổng hai biên đúng so với đổi nguồn, nên khử hằng số cộng theo ảnh. Dùng log điểm Z để khử hệ số nhân cho −0,209 [−0,343 đến −0,083]. Không có bằng chứng cải thiện phân biệt instance nhất quán. Không diễn giải nguồn gốc của khác biệt giữa hai nhóm từ mã ảnh.

Khi cùng bỏ γ hai miền so với mặc định, precision trung bình tại các ảnh dương tăng cho cả nhóm có và không có liên kết. B1 +0,666 và +0,649. Z +0,672 và +0,836. Cả bốn CI đều dương. Mỗi nhóm vẫn dùng thứ hạng toàn gallery. Đóng góp có trọng số vào gain Z là +0,113 và +0,698 mAP. Sai số tái lập AP từng truy vấn dưới 2,1×10⁻⁷. Mức tăng +0,811 không đạt ngưỡng. Không dùng ID nguồn trong suy luận.
