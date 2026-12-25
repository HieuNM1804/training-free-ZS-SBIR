# P157 · Phần dịch chuyển còn lại sau MLP

Khóa 2026-12-25T15:10:53.6439709+07:00, phát triển Ext‑1. P151 đang chạy, trên 10.000 sketch mất 2,31 mAP theo Shapley value so với 0,64 do thứ tự. P154–155 chưa cho thấy đổi query có lợi hơn ở sketch với patch đồng thuận. Kiểm tra dịch chuyển trong không gian đầu vào value sau LayerNorm. Chưa can thiệp.

X, Y, Z là 49 patch B10, A11, B11. Tâm hóa từng vector, nối tọa độ sqrt(d·eps) và chuẩn hóa đơn vị thành x,y,z. Lấy t=y−(y·x)x. Đo S=Σ(z·t)/Σ‖t‖² trên 49 patch. S=1 ngay sau attention, S=0 nếu MLP đưa về x. Đo tỷ lệ patch có z·t ≤ 0 và góc bước đầu qua Σ‖t‖². Không cần nhãn để đo. Kaggle CPU, đúng một sketch RGB, không thay attention, chưa chấm cách đọc mới.

Loại các nguồn đã dùng trong 625 cặp P154. Trong mỗi lớp chọn 20 nguồn còn ít nhất 2 sketch theo SHA256 tiền tố P157, chọn hai sketch cùng thứ tự hash. Chỉ dùng ID ở evaluator. H1 chênh S trong cặp dự báo chênh AP(FP)−AP(B10) âm. H2 cùng dấu ở AP(FP) và sau khi chiếu loại hiệu độ lớn bước đầu như P154. Đòi cận trên 95% âm ở cả hai chỉ số trước và sau kiểm soát, bootstrap ghép lớp 10.000 lượt seed 42. Nếu trượt không dùng S để thiết kế phép sửa. Đo thêm AUC ảnh nguồn, AP CLS và Psham. Đây là chẩn đoán liên hệ trong sketch, chưa tách riêng key và value sau MLP, không coi là độc lập với Ext‑1.
