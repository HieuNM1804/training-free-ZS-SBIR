# Ảnh sai lặp ở hạng đầu giải thích được bao nhiêu AP?

22/12/2026 · [Kế hoạch](role_crosshub-plan.md) · [B1 và CLS](../../../experiments/ext1_pair_replay/role_bcrosshub.py) · [Z](../../../experiments/ext1_pair_replay/role_ncrosshub.py) · [Số liệu](role_crosshub.txt) · [Cận đã đăng ký](role_hubcap-plan.md) · [B1](../../../experiments/ext1_pair_replay/role_bhubcap.py) · [Z](../../../experiments/ext1_pair_replay/role_nhubcap.py) · [Kết quả kiểm tra](role_hubcap.txt).

Ext‑1 phát triển, 14.179 sketch và 17.100 photo có bản trùng. Đánh dấu photo sai từng được ít nhất một lớp khác chọn sai ở top‑1. Ghi nhận chi phí theo hạng gốc rồi tính lại AP khi đưa toàn bộ ảnh đã đánh dấu xuống sau mọi ảnh đúng, giữ nguyên thứ tự còn lại. Không đổi baseline. CI95 ghép 25 lớp, 5.000 lượt seed 42, tập đánh dấu cố định. Cận này chỉ áp dụng khi chỉ hạ nhóm ảnh sai đó.

| Hệ | mAP | Lỗi top‑1 vào kéo | Tỷ lệ lỗi lặp ảnh | Phần AP mất | Cận Δ mAP | Đối chứng ngẫu nhiên cùng số lượng |
|---|---:|---:|---:|---:|---:|---:|
| CLS trong cache |30,161|8126/8994|95,53%|8,63%|chưa đo|—|
| B1 |68,803|581/3598|78,71%|11,96%|+1,297 [1,042, 1,575]|+0,367|
| Z |75,101|226/3075|86,83%|6,08%|+0,606 [0,502, 0,720]|+0,218|

Loại cả hai theo cận điểm trên Ext‑1. Cận CI trên B1 vẫn qua 1,50. Chỉ số chi phí tại hạng gốc lớn hơn mức lấy lại được do mẫu số hạng thay đổi. CLS ở đây lệch 0,13 so với 30,29 của đợt cũ, chưa xác định vì sao. Không nhập chung hai lần chạy. Có 3, 0, 4 trường hợp bằng điểm hạng đầu. Lượt Z chia nhỏ gallery ban đầu trượt kiểm tra AP. Khôi phục phép nhân gallery theo baseline cho sai số AP tối đa 0,00000501 và trung bình 2,68e−9.

Đọc CLS bằng đầu ra đóng băng cho thấy attention cuối tăng tỷ lệ thắng cặp ngẫu nhiên phía sketch 18,29 và 30,28 điểm trên B1 và Z. MLP cuối phía photo làm tỷ lệ này giảm 3,48 điểm trên CLS, nhưng thay đổi −0,30 và +0,31 trên B1 và Z, cả hai CI chứa 0. Cặp ảnh hạng cao có thiên lệch do chọn sau chấm. Đọc trung gian chưa phải can thiệp.
