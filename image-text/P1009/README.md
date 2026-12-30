# P1009 · Ảnh đúng có ít phải đổi cách nhận diện khi biết sketch?

Gọi q, p là xác suất từ sketch và photo. Đặt r ∝ q × p, S = qᵀp. Khi đó log S = −KL(r‖p) − KL(r‖q) − H(r). Đẳng thức đại số đúng không cần giả định độc lập. Diễn giải r là hậu nghiệm chung đòi prior đều và độc lập có điều kiện, chưa được chứng minh với CLIP. Ảnh đúng được dự đoán có KL(r‖p) nhỏ hơn ở cùng S. Phân tích sau chấm P931b, mỗi sketch một ảnh đúng và hai ảnh sai kẹp sát điểm, một ở trên và một ở dưới.

| P376 | Ext-1 | Ext-2 |
|---|---:|---:|
| Chọn đúng theo KL phía photo (%) | 46,85 [39,75, 54,55] | 54,10 [48,38, 60,29] |
| Chỉ đối thủ phía trên | 46,60 | 52,31 |
| KL phía sketch | 55,70 | 44,01 |
| Sau ghép thêm cosine và entropy photo | 52,63 (57) | 40,74 (27) |

Bác bỏ. Không đạt 55% trên cả hai mẫu và nhóm ghép thêm ít hơn 100 mỗi tập. Sau ghép chỉ một phía có thể còn, nên mức tham chiếu thực tế của P376 là 61,40 / 61,11% ở nhóm đó. Không suy rộng sang toàn gallery. Không dùng nhãn trong scoring. [Kế hoạch](plan.md) · [Bảng](effects1009.csv). Bootstrap ghép lớp 10.000 seed 42. T4 6,47 / 3,95 giây. Sai số đồng nhất dưới 1e-9, điểm gốc dưới 6,4e-7, thứ tự bộ ba khớp. Chạy p1009 rồi report1009.py. temp.txt là nháp, không dùng chạy.
