# P88 · Phân tích ngoại tuyến

Lỗi cần kiểm tra là CLIP và Z cùng xếp sai một bộ ba. Chưa có paired.npz lúc tạo công cụ. Bảy sketch giả kiểm chứng thao tác đếm và CI, chưa cho bằng chứng thực nghiệm. Bước tiếp theo là đọc bảng đã chấm Ext-1 bằng lệnh cuối dưới đây.

Từ gốc workspace, Python với NumPy (đã thử 2.2.6), Node 24 nếu dùng trình chạy gộp.

```powershell
node --check ket-qua/p88-stats/check.cjs
python -B ket-qua/p88-stats/test88.py
python -B ket-qua/p88-stats/p88.py
```

`node ket-qua/p88-stats/check.cjs --report` chạy cả kiểm thử và tổng hợp. Đọc `.method-worktrees/photo-phase-exchange/docs/results/one-sketch/sq_go88/out/paired.npz`, kiểm tra SHA nếu có summary.json, lưu report-*.json theo SHA dữ liệu và mã. Đây là tổng hợp hậu kiểm các bảng đã chấm, không xác nhận cách ly worker.

- `locked` gộp ba dải. Chênh biên theo điểm KD sau chuyển đổi, mỗi bộ ba một trọng số. `shared_delta_pp` là chênh tỷ lệ cả hai thắng S trừ X trong nhóm cả hai sai. `advantage_joint_win_pp` trừ tiếp cùng đại lượng trong nhóm chỉ Z sai (CLIP phải giữ đúng). Báo riêng cả hai vì khóa nói so với nhóm chỉ Z sai. `reject` dùng cận dưới CI của hiệu hai nhóm và hai biên, cùng dấu ước lượng tăng phá chung. Đánh giá S>I và +1,5 theo mAP@all Z riêng. CI percentile 10.000 mẫu ghép lớp seed 42, giữ mọi sketch, tính lại tỷ số, báo số mẫu hợp lệ và từng lần bỏ lớp. Null khi thiếu mẫu số.
- `exchange` đếm dấu CLIP và Z tại S, X, chuyển dấu từng đầu đọc, giao hai view, tách hòa. Mẫu số giữ cả hòa sau can thiệp. Không thay đối thủ khi mức gần nhất có nhiều ID. Không suy số loại riêng do trùng và do thiếu đối thủ. Thiếu dấu I, query, photo và biên photo trên bộ ba này.
- `overall` và `per_class` có joint theo dải Z 1–200, 201–1000, sau 1000 × CLIP × Z (sai, hòa, đúng). loss_pp chia tổn thất AP theo ba dấu CLIP khi Z sai, cột cuối do hòa Z đứng trước. tail gồm số ảnh đúng có lỗi chung ngoài 200 Z, vào, ra từ nhóm trong, ΔAP và tổng Δhạng nhóm ngoài, từ trong về sau 1000. Mỗi ảnh tính theo sketch. Thiếu phân bố từng hạng và top 1.
- `order_changes` fixed/broken chỉ là đảo thứ tự KD có thể gồm hòa, không dùng làm sửa/phá nghiêm ngặt. Vào/ra dùng topk riêng. `comparisons` lấy vế trái trừ phải. AP và precision thang 100, hits200 đếm ảnh. Bốn phần AP dùng ID theo hạng Z. CI thăm dò.
