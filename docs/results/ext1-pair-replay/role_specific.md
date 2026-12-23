# Tín hiệu phân biệt tâm lớp không chỉ được photo đúng ở các lỗi kéo dài

18/12/2026 · research/within-image-redraw-subspace tại e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4 · Ext‑1 phát triển. [Kế hoạch](role_specific-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_specific.py) · [Tổng theo lớp](role_specific.npz) · [CPU](../../../experiments/ext1_pair_replay/role_specific_report.py) · [Bảng](role_specific.txt)

**Loại cách đọc bằng bình phương độ đáp ứng trên từng photo.** Với ảnh neo q, gọi R là ma trận đáp ứng không gian đã trừ thành phần theo CLS và tổng thông điệp patch, chuẩn hóa Frobenius. Đo $E_q(g)=512\|R_qg\|^2$ trên CLS đơn vị của photo g. Tỷ lệ ưu tiên đúng trên phần lỗi kéo dài của z là **49,65% [44,63, 53,60]**, gần đối chứng dùng bản vẽ lớp ngoài 49,64%. Điều kiện vượt cả 50%, đọc đều U và lớp ngoài đều không đạt ở cả hai nhóm. Không thử ghép E vào z.

## Giới hạn của bằng chứng từ tâm lớp

[Phép đo theo tâm](redraw_contrast.md) phát hiện R có năng lượng cao ở hướng nối tâm lớp của q tới lớp khác. Với p ảnh đúng và n ảnh sai, độ nhạy theo hướng đó có dạng bình phương của hiệu. Trong khi đó thứ tự E lại do tích vô hướng sau quyết định

$$E_q(p)-E_q(n)=512\langle R_q(p-n), R_q(p+n)\rangle.$$

Độ dài của $R_q(p-n)$ không cho biết dấu của tích. Ví dụ khi $R_qp=-R_qn$, hai độ dài bằng nhau dù hiệu có thể lớn. Thử nghiệm cũng đổi từ trung bình lớp sang từng ảnh, và chọn mẫu từ lỗi của một đầu đọc có liên hệ. Không thể gán toàn bộ mức giảm cho việc mất dấu.

## Cặp photo cố định, đổi bản vẽ cung cấp R

Đếm các lần E của photo đúng lớn hơn E của photo sai, hòa cho nửa. Tính theo chi phí AP trước can thiệp. Tái lập cùng mẫu [đối chứng bản vẽ](role_peer.md) với hai seed 42 và 43, mỗi query 1.024 bộ mỗi seed. Nhóm kéo dài sai ở [cả bốn trạng thái](route_xor.md). Nhóm con yêu cầu thêm ảnh nguồn đúng và sketch sai ở cả hai câu. Bản vẽ lớp ngoài đến từ lớp khác cả p lẫn n.

| Bản vẽ cung cấp N | Lỗi kéo dài | Nhóm con |
|---|---:|---:|
| Chính bản vẽ bị lỗi |49,65% [44,63, 53,60]|49,00% [43,48, 53,48]|
| Bản khác cùng nguồn |64,84% [61,28, 68,75]|65,72% [62,04, 69,71]|
| Khác nguồn cùng lớp |68,09% [64,28, 72,50]|68,81% [65,04, 73,00]|
| Lớp ngoài |49,64% [46,21, 52,56]|49,08% [45,55, 52,24]|
| U của chính bản vẽ bị lỗi |50,54% [44,69, 55,21]|51,28% [44,57, 56,49]|

Ở hai nhóm, độ chênh bản khác cùng nguồn trừ bản đang bị lỗi là **15,19 [11,60, 19,54]** và **16,72 [12,94, 21,32]** điểm phần trăm, đều dương ở 25/25 lớp. Trung bình E của p trừ n ở nhóm kéo dài là −0,029 [−0,355, 0,277] với bản gốc và +1,131 [0,734, 1,595] khi đổi sang bản khác cùng nguồn. Với lỗi khác, N của bản gốc đạt 58,69%, chênh với U −1,30 [−3,18, 0,88]. Mọi số trên có điều kiện chọn theo lỗi và không phải mức AP hiệu dụng.

Đích đầu tiên và thứ hai có cùng tổng trọng số theo từng lớp và từng seed với phép lấy mẫu trước. Sai số tối đa khi so với double trên các hàng kiểm tra là 2,23 × 10⁻⁵ đơn vị E. Bootstrap theo cụm lớp, 5.000 lượt seed 42. Tất cả ảnh dùng RGB chuẩn ViT‑B/32. Phép đo chỉ dùng bản vẽ và nhóm nguồn khác để chẩn đoán. [Đối chứng hoán đổi hai thành phần](role_crossed.md) kiểm tra liệu bước loại hướng trùng có làm xuất hiện chênh này.
