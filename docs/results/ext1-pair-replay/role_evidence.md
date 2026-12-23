# CLIP xếp hạng sketch và photo khác nhau như thế nào?

18/12/2026 · Sketchy Ext‑1 phát triển · e04f01ef · T4 · CLIP ViT‑B/32 khóa trọng số. Giữ 14.179 sketch, 17.100 photo, ảnh trùng và đầu vào RGB. Chỉ số chính là mAP@all. Các CI95 dùng 5.000 lần lấy lại theo 25 lớp, seed 42. [Tái lập](refine_replay.md).

## Kết quả có thể dùng để so sánh

B1 đạt 68,803. B1 × W0 đạt 74,668. Đầu đọc z dùng từ đạt 78,014 trên cùng Ext‑1. Cấu hình 78,812 thắng 13/25 lớp so với z, CI đồng thời của hiệu là [−2,675, 4,271] nên không chọn. [Đối chiếu 24 cấu hình](role_bridge.md). Không dùng các số này làm ước lượng trên tập độc lập.

## Chẩn đoán có kiểm soát

- MLP cuối ở cả hai miền làm thay đổi mAP −6,235 với cosine CLS và +4,303 với z. [Tuyến tính hóa](role_link.md) cho thấy phía sketch có thể tạo hiệu ứng MLP dương dù photo vẫn tuyến tính. [Ghép hai ảnh](role_assignment.md) phát hiện đánh đổi nhận diện lớp và ghép đúng ảnh trong lớp.
- [MVP ràng buộc](role_constrain.md) đạt 77,970, kém trực tiếp z. Chỉ giảm đóng góp của các từ có xác suất sau quan sát sketch không vượt prior bị chặn ở +0,584 mAP, ngay cả khi biết nhãn. Không mở rộng kết luận này sang các nhóm khác.
- [Ưu tiên chung trên CLS](role_sharedwrite.md) có thể nhận diện từ CLS không nhận patch. [Phép chiếu tương ứng trên R](role_classmean.md) không có tác dụng đáng kể. Các đối chứng 74,853 và 76,368 dùng nhiều sketch và thông tin nhãn chỉ sau khi xếp hạng, không phải điểm phương pháp. [Tách tương tác head](role_coaddress.md) cũng chưa vượt R và CR qua bootstrap.

Chưa chứng minh đặc tính thị giác nào như texture hay nền gây ra các ưu tiên này. Chưa đủ bằng chứng về tính mới và khả năng tổng quát của một phương pháp mới.

## Phạm vi đóng góp

Mô hình xác suất của z có tiền lệ trong [Johnson và cộng sự](https://arxiv.org/abs/2210.01883). Tối ưu với ràng buộc trên phân bố ẩn có tiền lệ trong [Graça và cộng sự](https://proceedings.neurips.cc/paper_files/paper/2007/hash/73e5080f0f3804cb9cf470a8ce895dac-Abstract.html) và [Ganchev và cộng sự](https://www.jmlr.org/papers/v11/ganchev10a.html). Điểm mới cần đánh giá ở MVP là cố định tỷ lệ các từ bị giảm xác suất theo sketch. Kết quả không ủng hộ dùng ràng buộc này làm đóng góp chính. Cận một phía đã được [kiểm tra độc lập](../../../experiments/ext1_pair_replay/role_interval_check.py). Không có đánh giá ngoài Ext‑1 trong loạt thí nghiệm này.

[Tách value trước khi nhân attention](role_carrier.md). Bỏ phần chung giữa 49 patch làm giảm 1,639 mAP. Chạy role_carrier sau role_coaddress, rồi role_carrier_report.

[Tích chéo](role_mixed.md) và [đối chứng theo vị trí](role_orientation.md). Chạy role_mixed sau role_carrier, tiếp theo role_orientation và hai báo cáo _report tương ứng.

[Hướng chung của 12 head](role_headspan.md) trong tương tác theo vị trí cho 72,462 mAP so với 71,435 khi chỉ giữ phần trực giao. Cả hai đều chưa vượt R. Chạy role_headspan sau role_orientation rồi role_headspan_report.

[Tách tổng attention và chuẩn thông điệp](role_factor.md). Chạy role_factor sau role_headspan rồi role_factor_report.

[AP và chọn nguồn ở cùng bản vẽ](role_joint.md) dùng role_joint_report với các bảng đã lưu.

[Lỗi hai chiều trên một cặp photo](role_biflip.md). Chạy role_biflip sau role_preference, rồi role_biflip_loo và hai báo cáo _report.

[Độ ổn định theo lớp trên toàn Ext‑1](role_robust.md) · [Ghép cặp hai chiều](role_quadpath.md) · [Đối chứng thay bản vẽ](role_quadsibling.md). Thứ tự chạy GPU là role_quadpath rồi role_quadsibling, sau đó chạy các tệp _report tương ứng trên CPU. role_robust_report dùng các bảng AP đã lưu.

[So sánh trên cùng truy vấn ở mAP@all và mAP@200](role_depth.md). Hai phép đo dùng chung thứ hạng trên Ext‑1.

[Cận cho mọi tỷ lệ giữa hai nhóm từ và hai đối chứng](role_priorbound.md). Chạy lần lượt role_incidence, role_placebo, role_priorbound rồi các tệp _report trên CPU.

[Hình học và xếp hạng qua block cuối](role_geometry.md) · [Trừ đáp ứng CLS cô lập](role_wordbias.md). Chạy role_wordbias, role_geometry và role_frontier rồi các báo cáo _report.

[Phân rã thứ tự từ và MVP ngoại suy bị loại](role_spectrum.md). Chạy role_spectrum, role_vocaborder và role_transportstep, sau đó các tệp _report tương ứng.

[Kiểm tra giả thuyết hai tên trên một photo](role_inclusion.md) dùng role_inclusion rồi role_inclusion_report. MVP đã bị loại.

[Thứ tự từ của từng miền](role_orderdomains.md). Chạy role_orderdomains rồi role_orderdomains_report.

[Kiểm soát quần thể đối chứng](role_poolrank.md) · Chạy `role_substitute`, `role_balancedwords`, `role_poolrank`, `role_poolrank_strict`, `role_poolcontrols` rồi các mô-đun `_report` tương ứng. Hai lần đếm hạng dùng chung `role_poolrank_report`. Xem thêm [độ phủ theo lớp](role_robust.md) và [kết quả cấu hình khóa](../z-transfer/README.md).
