# Cập nhật sớm CLS ở block 11 và chặn phản hồi trực tiếp

22/12/2026 · `research/extrinsic-cls-write` từ `4922e206` · Kaggle T4 số 0 cho B1 và số 1 cho Z · [Kế hoạch](role_exwrite-plan.md) · [Mã B1](../../../experiments/ext1_pair_replay/role_bexwrite.py) · [Mã Z](../../../experiments/ext1_pair_replay/role_nexwrite.py) · [Đối chiếu](../../../experiments/ext1_pair_replay/role_exwrite_report.py) · [Bảng](role_exwrite.txt).

Loại E và F. Ext‑1 phát triển, đủ 14.179 sketch và 17.100 photo kể cả ảnh trùng. A là gốc. F gửi value từ CLS vừa cập nhật cho patch với cùng trọng số attention. E còn loại đóng góp trực tiếp của từng patch khỏi riêng thông điệp gửi về patch đó. Không có nhãn trong biểu diễn, không đổi gallery, không tuning. Các CI95 ghép theo 25 lớp và bootstrap 5.000 lượt seed 42. Đơn vị điểm mAP@all.

| Hệ | A | F | E | E−A [CI95] | E−F [CI95] |
|---|---:|---:|---:|---:|---:|
| B1 |68,803|68,198|68,141|−0,662 [−1,168, −0,151]|−0,057 [−0,087, −0,031]|
| Z |75,101|74,295|74,242|−0,859 [−1,446, −0,263]|−0,053 [−0,079, −0,028]|

Trung vị khoảng cách giữa hai vector đơn vị sau CLIP là 0,08317 cho F với A và 0,00344 cho E với F. Nếu biết trước AP để chọn tốt hơn giữa E và F, mức tăng tối đa so F là 0,025 B1 và 0,026 Z. Nếu còn chọn được cả A thì tăng tối đa so A là 0,616 và 0,533. Đây chỉ là trần chẩn đoán cho lựa chọn hữu hạn trên gallery hiện có.

Phần lớn mức giảm xuất hiện khi đổi thời điểm lấy value. Ảnh hưởng do loại phần quay về patch nguồn trong biến thể này nhỏ. Chưa thể suy diễn về mọi đường truyền trong CLIP gốc vì chỉ F và E mới gửi CLS sau cập nhật ngay trong cùng block. Không thử cứu bằng thay tầng hoặc hệ số.
