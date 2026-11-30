# Loại cấu hình cô lập ngữ cảnh qua danh từ

Can thiệp sâu vào text encoder đã chạy, nhưng **chưa tạo method đủ hiệu quả hoặc novelty**. Trên 768 query mỗi split, nó tăng 0,229 điểm mAP ở Ext-1 và giảm 1,116 ở Ext-2. Cấu hình không qua điều kiện phát triển; không dò thêm layer hay strength để cứu kết quả.

| Bộ đọc semantic | Ext-1 delta mAP | Ext-2 delta mAP |
|---|---:|---:|
| Cả câu contextual donor | −1,419 | −2,530 |
| Carrier cùng vị trí token | +0,174 | −1,597 |
| Chỉ đường context → noun → EOS | +0,229 | −1,116 |
| Cùng đường, tráo danh sách context | +0,247 | −1,813 |
| Đối chứng cộng embedding trước đó | +1,136 | +2,069 |

Baseline cùng mẫu là 74,0539 / 74,6448. Carrier và donor có cùng vị trí noun/EOS và cùng chiều dài prefix. Tất cả 12 block dùng một cơ chế thay noun trajectory cố định; EOS chạy bình thường, không đổi attention hay ghép score. Nguồn context là co-report của CLIP, không phải annotation về vật thể thật. [Giao thức và prior art](TARGET_MEDIATION_PROTOCOL.md).

Can thiệp giúp so với carrier khoảng 0,054 / 0,481 điểm, nhưng không vượt additive control trên split nào. Ở Ext-1, context bị tráo còn cho điểm nhỉnh hơn. Điều này không ủng hộ giả thuyết cơ chế ở cấu hình đã thử. Nó không bác bỏ mọi dạng contextual disambiguation. Prefix trung tính được padding vẫn có thể ngoài phân phối; kiểm soát vị trí không biến nó thành một semantic null đã được xác định.

Kaggle offline hai T4, frozen B/32, không gradient/training. Thời gian pilot khoảng 35,2 / 27,3 giây gồm tạo text bank và chấm. Same-prompt transplant, native reader và empty-context identity sai số 0; singleton so với batch dưới 4,77e-7. Hash tham số trước/sau giống nhau. Phát lại toàn bộ AP/P từ text bank đã lưu, đối chiếu công thức rank độc lập: sai số AP tối đa 2,384e-7.

Đã lưu nguồn, path IDs, AP/P từng query và log; text banks tái tạo được giữ tại Kaggle. Archive nhỏ SHA-256 `5804b356074eb6bdcd942272a44504203cfe956b776ad6dfd30e1d28e2ceced4`. [Bằng chứng](results/target-mediated-context/compact-evidence.zip) · [Kiểm chứng](results/target-mediated-context/remote-snapshot/verification.json).
