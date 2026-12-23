# Mức tăng nào thuộc về cơ chế mới?

22/12/2026 · 4922e206 · Sketchy Ext‑1 phát triển · 14.179 sketch, 17.100 photo đầy đủ. B1 dùng 601 tên, Z một từ điển là [N](role_zminus.md). [Z cũ](../z-transfer/README.md) là tham chiếu lịch sử. Mỗi hàng chấm riêng, không ghép từ điển. Bootstrap ghép theo 25 lớp, 5.000 lần seed 42. Đổi từ điển hoặc đưa một phép đọc đã biết vào baseline chưa đủ để tính là đóng góp.

## Tách hai thay đổi đã biết

[Kế hoạch](role_nfactor-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_nfactor.py) · [Đổi chéo](../../../experiments/ext1_pair_replay/role_ncross.py) · [Bảng](role_nfactor.txt) · [Kết quả chi tiết](role_duo.txt).

| Từ điển | Sketch | Photo B1 | Photo softmax |
|---|---|---:|---:|
| 601 | B1 |68,803|71,810|
| 601 | CLIP gốc |[68,951](role_b1inverse.md)|74,587|
| 32.875 | B1 |62,980|71,548|
| 32.875 | CLIP gốc |67,368|75,101|

Trên từ điển CLIP, chia đều hiệu tương tác cho hai phía, phần thay photo là 8,151 [5,048, 11,703] và thay sketch 3,971 [2,703, 5,321]. Phần photo vượt một nửa 2,090 [0,481, 3,891]. Hai góc tái lập sai khác AP tối đa 5,01 × 10⁻⁶. Cả 12,122 điểm là đối chứng giữa hai cách đọc, lấy B1 68,803 làm mốc gốc. Tương tác giữa thay từ điển và thay cả hai đầu đọc là +6,337 [2,875, 10,447].

## GPU 0 và GPU 1

[B1](role_foil-plan.md) · [Mã B1](../../../experiments/ext1_pair_replay/role_foil.py) · [Z](role_nrival-plan.md) · [Mã Z](../../../experiments/ext1_pair_replay/role_nrival.py) · [Ghép gần](role_nearconf-plan.md) · [Kiểm chứng](../../../experiments/ext1_pair_replay/role_duo_report.py).

Phần nằm ngoài không gian tuyến tính hạng 511 của B1 chiếm 11,45% tổng bình phương xác suất. Khôi phục phần đó cho softmax chỉ giúp 0,623 [0,292, 0,989] ở @all và 0,045 [−0,160, 0,269] ở @200. Đối sánh xác suất thắng một đối thủ đều đạt 61,11. Loại. Phép chiếu có thể tạo hệ số âm, chỉ dùng làm đối chứng.

Z có 8.191.086.148 đảo hạng. Trừ đối chứng hoán vị, ảnh đúng thấp hơn ảnh sai 0,02035 [0,01293, 0,02693] về hỗ trợ từ gần nghĩa. Dấu ngược dự báo. Khi ghép điểm và độ tự tin, phần mất AP bao phủ 44,58% cho Z và chỉ 0,77% cho B1. Hiệu đúng trừ sai ngay trên với Z là −0,00344 [−0,00714, 0,00070], ngay dưới là −0,00334 [−0,00702, 0,00081]. Không có căn cứ sửa bằng mật độ tên. Chưa suy rộng phép ghép sang B1.


