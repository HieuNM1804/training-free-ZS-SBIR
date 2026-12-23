# Cùng tên, dãy xác suất nào gây hại?

22/12/2026 · `research/redraw-error-identity` · 4922e206 · [Kế hoạch](role_idcost-plan.md) · [Tính toán](../../../experiments/ext1_pair_replay/role_idcost_report.py) · [Bảng](role_idcost.txt)

| Thành phần chuyển từ B1 sang W₀ | Lợi | Hại | Ròng | Cận đổi lại riêng phần đó từ W₀ |
|---|---:|---:|---:|---:|
| Thứ tự tên sketch |1,277|0,154|1,123|0,992|
| Dãy giá trị sketch |0,698|0,265|0,434|0,979|
| Thứ tự tên photo |0,716|0,310|0,407|0,290|
| Dãy giá trị photo |5,019|1,198|3,821|1,260|

**Bác dự báo hại lớn nhất.** Ba hiệu so với phần hại do dãy photo có CI chứa 0. Cận là mức tăng mAP tối đa trên chính mẫu này khi biết AP từng truy vấn và chọn giữa W₀ với trạng thái đảo duy nhất phần đã xác định trước. Không cho phép chọn cách khác cho từng ảnh gallery. Cả bốn cận dưới 1,5. Nếu chọn tự do một trong năm bảng xếp hạng, cận +2,817, không phải một phương pháp được phép.

Tương tác thứ tự sketch với dãy giá trị photo tăng phần lợi +0,229 [−0,381, 0,834] và giảm phần hại 1,699 [0,988, 2,588] nếu lấy B1 làm chuẩn. Điều này phụ thuộc định nghĩa hai phần. Xem [kế hoạch kiểm tra đổi mốc](role_idanchor-plan.md).
