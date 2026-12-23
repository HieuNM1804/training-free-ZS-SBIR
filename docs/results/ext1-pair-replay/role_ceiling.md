# Cận trên khi chỉ sửa lỗi do một tọa độ cùng chi phối

18/12/2026 · research/word-conditional-patch-response · e04f01ef · Ext‑1 phát triển · T4 · [Thiết kế và chứng minh](role_ceiling-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_ceiling.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/check_role_ceiling.py) · [Số liệu](role_ceiling.txt)

Chọn tọa độ w đứng đầu **vector z của sketch** trước khi nhìn photo. Một ảnh mang cờ 1 khi w chiếm hơn nửa tích với sketch. Cờ 0 vẫn có thể có một tọa độ khác đóng góp quá nửa. Giữ mọi đảo hạng ngoài nhóm. Với từng ảnh đúng i, đếm số ảnh sai buộc ở trước u(i). Ảnh đúng thứ j phải có ít nhất u_(j) ảnh sai trước nó, vì j ảnh đúng đầu đều có u không vượt số ảnh sai trước ảnh đúng thứ j. Do đó trung bình j/(j+u_(j)) chặn trên AP. Đã kiểm tra trên 3.840 ràng buộc, mỗi ràng buộc 120 thứ tự.

| Cờ đúng, sai | Tỷ trọng lỗi | Tăng nếu sắp lại từng đoạn liên tiếp hợp lệ bằng nhãn | Cận tăng mAP |
|---|---:|---:|---:|
| 0,0 |84,74%|4,035|16,047|
| 0,1 |9,85%|0,153|1,325|
| 1,0 |2,80%|0,039|0,493|
| 1,1 |2,61%|0,126|0,478|

Cận 0,478 [0,233, 0,791] ở hàng cuối loại hướng chỉ sửa các đảo hạng khi w chi phối cả hai. Các cận thuộc các ràng buộc khác nhau, không cộng lại. Kết quả oracle dùng nhãn, chỉ để phân tích. [Đối chứng chọn từ](role_tilt.md). Mọi ảnh trùng giữ nguyên. CI bootstrap ghép 25 lớp 5.000 lần seed 42.
