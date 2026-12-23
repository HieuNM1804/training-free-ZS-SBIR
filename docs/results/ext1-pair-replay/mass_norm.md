# Tách tử số và chuẩn của chỉ số tính từ chính photo

[Kế hoạch](mass_norm-plan.md) · [Mã T4](../../../experiments/ext1_pair_replay/mass_norm.py) · [Dữ liệu](mass_norm.npz) · [CPU](../../../experiments/ext1_pair_replay/mass_norm_report.py) · [Kết quả](mass_norm.txt)

17/12/2026, `research/conditional-patch-moment`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Kaggle T4. Sketchy Ext‑1 phát triển. Với [phép đo trên photo](mass_self.md) trước căn, hai tử số bằng nhau tới sai số tương đối 7,78 × 10⁻¹⁶ và chuẩn tăng trên 17.100/17.100 photo. Sau căn có dấu, tách tử số và nghịch đảo chuẩn theo hai thứ tự. Hai phần ưu tiên hai photo khác nhau trên 6,984% và 7,820% số cặp. Trung bình hai thứ tự, nhóm này chiếm 7,183%. Với hai nguồn đích, thay đổi tỷ lệ chọn ảnh theo phần chuẩn trong nhóm đó là +0,241 [−0,094, 0,595] điểm phần trăm. Bootstrap ghép 25 lớp, 5.000 lượt, seed 42.

**Không qua ngưỡng 10% đã chốt.** Chưa thể quy khả năng dự báo của h sau căn cho riêng chuẩn. Chỉ số này là đối chứng từ từng photo. Chuẩn của sketch cố định trong một truy vấn không thể tự làm đổi thứ hạng.
