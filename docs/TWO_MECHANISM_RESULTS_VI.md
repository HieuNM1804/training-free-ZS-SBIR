# Hai nguồn tăng điểm hiện có: hiệu năng khá, novelty chưa đạt

Đây là phép đo feasibility theo mục tiêu cập nhật cho phép hai method và đích khoảng 80/77/80. WaffleCLIP, DualPrompt adaptation và donor64 đều giữ nhãn novelty thấp; không xem tổ hợp là contribution mới.

Toàn bộ 14.179/12.694/2.130 query, gallery 17.100/12.552/27.262, Kaggle offline hai T4, CLIP B/32 đóng băng, không gradient/training. Không chọn cấu hình riêng theo split. TU-Berlin giữ nguyên cấu hình từ Sketchy.

| Điều kiện | Ext-1 mAP | Ext-2 mAP@200 | TU-Berlin mAP |
|---|---:|---:|---:|
| Semantic | 75,342 | 72,687 | 73,459 |
| Semantic + donor64 | 80,137 | 75,729 | 78,132 |
| WaffleCLIP | 75,909 | 73,244 | 75,261 |
| WaffleCLIP + donor64 | 80,341 | 75,873 | 79,284 |
| DualPrompt | 76,692 | 74,555 | 74,356 |
| DualPrompt + donor64 | 80,834 | 76,513 | 78,397 |

DualPrompt thêm +0,698/+0,784 trên donor64. Tương tác factorial của hai thành phần là −0,652/−1,083 điểm theo query; khoảng bootstrap class-macro 95% là [−1,176; −0,244]/[−2,155; −0,323]. Do đó có lợi ích bổ sung nhưng không cộng dồn đầy đủ. WaffleCLIP thêm +0,204/+0,144; không phát triển tổ hợp này thành contribution.

Trên TU-Berlin, WaffleCLIP thêm +1,152 điểm trên donor64; DualPrompt thêm +0,265. Cả hai vẫn có tương tác âm. Không ghép kết quả tốt nhất theo dataset thành một method: chưa có cấu hình cố định đạt đồng thời khoảng 80/77/80. Đích số hiện gần hơn, nhưng yêu cầu hai contribution có novelty vẫn chưa đạt.

Replay độc lập toàn bộ AP và precision khớp trong 2,99e-7/5,97e-8. Hash nguồn, text banks và thứ tự query khớp. Hash tham số trước/sau bất biến. Archive chứa nguồn, log và AP từng query của cả ba benchmark; bank lớn có thể tái tạo trên Kaggle.

[Protocol](TWO_MECHANISM_FEASIBILITY_PROTOCOL.md) · [Ext-1](results/two-mechanism-feasibility/remote-snapshot/full-sketchy_1.json) · [Ext-2](results/two-mechanism-feasibility/remote-snapshot/full-sketchy_2.json) · [TU-Berlin](results/two-mechanism-feasibility/remote-snapshot/full-tuberlin.json). SHA-256 archive: `e2206abae48ffdb0397811fd83c9ad52425db8de1ab903b2203e099aa1c49db8`.
