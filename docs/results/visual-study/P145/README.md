# P145 · Hai phía cùng thay đổi ở attention 11

**Bác dự đoán đồng thời.** So với tổng thay đổi từng phía giữ đối tác tại FP, đọc cả hai phía sau attention 11 làm giảm thêm 3,074 điểm so với cách tính tương ứng ở block 10. P113b đã ghi hiệu ứng mAP này. Phép kiểm tra mới cho thấy CI95 của hiệu ứng theo tỉ lệ cặp đúng toàn bảng và biên trên nhóm sai dai dẳng đều chứa 0. Không quy cho suy giảm phân biệt đồng loạt. Không suy từ riêng hai CI sang khác biệt có ý nghĩa giữa nhóm.

| Đại lượng | D | CI95 ghép lớp |
|---|---:|---:|
|ap_all|-3.074095|[-5.116565, -1.396377]|
|ap200|-2.912444|[-4.616660, -1.391955]|
|hits200|-6.099725|[-10.252581, -2.696106]|
|pair|-0.829326|[-1.756450, 0.023692]|
|margin|-0.007516|[-0.015533, -0.000815]|
|persistent|-0.002518|[-0.010605, 0.004076]|
|rest|-0.011025|[-0.019082, -0.004301]|

Chạy check.py với 142 phần P113b đã kiểm tra checksum trên 14.179 sketch Ext‑1. Điểm AP và tỉ lệ cặp đúng dùng điểm phần trăm. Biên dùng cosine. Xem [định nghĩa](plan.md). Thiếu hai phép đo chéo A,B và B,A để tách tương tác riêng của bước attention. Không thay cấu hình P144 theo phân tích này. Không chạy chuyển giao.
