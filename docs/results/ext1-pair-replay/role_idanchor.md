# Tương tác bền khi đổi mốc, cách chia lợi và hại thì không

22/12/2026 · `research/redraw-error-identity` · 4922e206 · [Kế hoạch](role_idanchor-plan.md) · [Tính toán](../../../experiments/ext1_pair_replay/role_idanchor_report.py) · [Bảng](role_idanchor.txt) · [Đối chứng trước](role_idcost.md)

**Rút diễn giải tương tác chủ yếu làm giảm phần hại.** Hai yếu tố là thứ tự tên sketch và dãy giá trị photo trên cùng 601 tên. Tương tác +1,929 [0,943, 3,057] điểm mAP là tổng hai cột giữa, không phải điểm tăng thêm ngoài +5,785. So sánh bốn điểm cắt AP xác định riêng trên từng sketch. Các ô là đóng góp vào sai phân bậc hai, có thể âm.

| Điểm cắt | Tăng phần trên | Giảm phần dưới | Giảm phần dưới trừ tăng phần trên [CI95] |
|---|---:|---:|---:|
| B1 |0,229|1,699|1,470 [0,613, 2,442]|
| W₀ |−0,289|2,217|2,506 [1,644, 3,395]|
| Trung điểm B1 và W₀ |0,493|1,436|0,943 [−0,054, 1,976]|
| Trung bình 16 trạng thái |1,063|0,866|−0,196 [−1,198, 0,729]|

Đối chứng không cần mốc AP. Giữ nguyên dãy giá trị sketch và thứ tự tên photo. Hai thành phần còn lại có thể lấy từ cùng một hệ hoặc từ hai hệ khác nhau. Trong mỗi cặp trạng thái, xét AP cao hơn và thấp hơn của từng truy vấn. Khi chuyển từ khác hệ sang cùng hệ, cực đại tăng 1,110 [0,297, 1,998] và cực tiểu tăng 0,818 [0,150, 1,572]. Hiệu cực tiểu trừ cực đại là −0,292 [−1,490, 0,838]. Đây là hai phần của cùng tương tác, không phải phương pháp chọn trạng thái. Tất cả khoảng dùng bootstrap ghép 25 lớp 5.000 lượt có điều kiện trên Ext‑1.
