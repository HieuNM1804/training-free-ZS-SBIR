# MVP thay CLS của sketch bằng một hướng tiếp tuyến

18/12/2026 · research/patch-tangent-readout từ e04f01ef40504c31c564b8cfdf6853175ac83488 · Kaggle Tesla T4 · Ext‑1 phát triển.

[Chẩn đoán hai phía](role_boundary.txt) cho chênh +77,65 và +21,60 điểm phần trăm ở biên cosine và z. Giả thuyết mạnh hơn để bác bỏ là hướng tăng năng lượng đáp ứng của các patch có thể tự xếp hạng đúng cả xa biên. Với q là CLS đơn vị, M = RᵀR, thay q bằng chuẩn hóa của (I − qqᵀ)Mq. Đây là nghiệm cực đại hóa ⟨Rv,Rq⟩ dưới ràng buộc v vuông góc q và có độ dài 1. Chỉ một tích vô hướng với CLS photo. R tính theo đúng 49 patch và attention sẵn có trên ảnh RGB chuẩn. Không dùng text hay chỉnh sửa ảnh. Không thêm tham số. Chạy cosine gốc và đối chứng bỏ ràng buộc vuông góc Mq để tách hiệu quả của ràng buộc. Không dùng nhãn trong tính vector hay điểm.

Giữ MVP khi mAP đạt 71,39 trở lên và vượt cả fixed-prefix cùng điều kiện lẫn Mq qua CI95 bootstrap ghép theo lớp 5.000 lượt seed 42. So thêm R 72,53. Nếu trượt, loại ngay. Chỉ đo thay đổi AP và precision, không cộng lại bất kỳ thành phần nào. Dùng đúng evaluator trên đủ 17.100 ảnh gồm trùng.
