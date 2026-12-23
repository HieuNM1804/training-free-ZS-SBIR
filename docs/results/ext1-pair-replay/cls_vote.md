# Phép dịch chung và thứ hạng ở CLS cuối

[Kế hoạch](cls_vote-plan.md) · [Trích dữ liệu](../../../experiments/ext1_pair_replay/cls_vote.py) · [Vector đã lưu](cls_vote.npz) · [Đối chứng](cls_vote.txt) · [Phân rã sau L2](cls_cross.txt) · [Đổi hạng](cls_flip-plan.md) · [Mã kiểm tra](../../../experiments/ext1_pair_replay/cls_flip_report.py) · [Bootstrap](cls_flip.txt)

Ext‑1 phát triển, mẫu theo SHA256 đường dẫn, 1.024 sketch và 1.024 photo. CPU phân tích lại kết quả CLIP đã lưu trên `research/shared-token-gain`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Chỉ xét xác suất so sánh đúng trong cặp lớp, không dùng làm mAP. Mỗi cặp lớp một phiếu, 5.000 bootstrap seed 42. Không thay gallery benchmark. Native CLS có xác suất đúng 77,97%, trừ tâm sketch 23 lớp ngoài cặp lên 91,15%. Phép trừ cần nhiều sketch, chỉ để chẩn đoán.

Tắt MLP cuối làm tỷ lệ hai lớp cùng thích một photo tăng 4,49 điểm phần trăm [1,01, 7,91] và lợi ích trừ tâm tăng 2,48 [1,29, 3,65]. Bác bỏ dự đoán ban đầu về MLP. Phép phân rã sau L2 gán −2,04 điểm của bias LN cuối cho phần dư dù đó là hằng cộng trước L2. Không suy cơ chế riêng theo ảnh từ phân rã đó.

Phục hồi bias LN cuối làm 10,39% so sánh đổi thứ hạng và 0% đảo ngược chiều trên cùng cặp photo. Với MLP12 lần lượt là 6,43% và 2,42% số lần đổi [1,85, 3,11]. Cận sau là tỷ trọng tối thiểu mâu thuẫn với phép dịch chung. Không suy rằng phần còn lại đều do dịch chung. Sai số năng lượng ngoài mặt phẳng là 14,40% cho MLP và xấp xỉ 0 cho bias. Các kết quả này chỉ áp dụng cho CLS, chưa suy ra tác động lên fixed-prefix.

## Phần lỗi ngoài dịch tâm

[Thiết kế cận](cls_floor-plan.md) · [Mã](../../../experiments/ext1_pair_replay/cls_floor_report.py) · [Bảng](cls_floor.txt) · [Bất biến chuẩn](cls_reverse-plan.md) · [Mã](../../../experiments/ext1_pair_replay/cls_reverse_report.py) · [Bảng](cls_reverse.txt)

Với q đã L2, kể cả được chọn ngưỡng riêng cho từng cặp photo từ nhãn, lỗi so cặp của CLS còn ít nhất 5,024 trên 22,029 điểm gốc, tức 22,81% [17,30, 28,92]. Nếu cho phép đổi chuẩn q trước dịch thì cận yếu hơn là 2,23% lỗi. Tắt MLP giảm cận cố định 0,755 điểm và tăng AUC 0,564 điểm. Với chuẩn độ lệch chuẩn điểm trên 23 lớp ngoài cặp, chênh lần lượt −0,736 và +0,553. Đây là chẩn đoán dùng nhiều ảnh.

Khôi phục MLP12 làm sai cả hai lựa chọn trước đó đúng trong 0,00742% bộ bốn và sửa cả hai trong 0,00107%. Hiệu 0,00635 [0,00298, 0,01089] điểm phần trăm. Bias LN cho đúng 0 cả hai. Hiệu ứng bất biến chuẩn nhỏ. Khi tính từng lựa chọn riêng, MLP sửa được 3,889% và làm sai 2,542%. Phân biệt giữa lớp và tỷ lệ đúng thô có thể biến đổi theo hai hướng khác nhau. Không kết luận nên bỏ MLP hay đây là nguyên nhân chính của lỗi Gram.
