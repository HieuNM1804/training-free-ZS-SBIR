# P173 · Thang điểm cosine che bớt chênh lệch giữa bản vẽ cùng nguồn

**Chẩn đoán trên Sketchy Ext‑1.** Với 2.499 nguồn có ít nhất hai sketch, D dự báo đúng bên có AP lớn hơn trong 88,79% cặp FP, cao hơn M 4,27 điểm phần trăm [3,04, 5,51]. Tính chỉ báo trên nửa gallery rồi xét AP trên nửa còn lại, đổi vai và lấy trung bình, giữ mọi ID. Đây là tỷ lệ đồng thuận theo nguồn và lớp, không phải mAP. Hai nửa có thể có nội dung trùng. Chưa có kết luận chuyển giao.

|Biểu diễn|M (%)|S (%)|D (%)|D trừ M, điểm phần trăm [CI95]| 
|---|---:|---:|---:|---:|
|CLIP|94,77|41,59|95,66|+0,89 [0,48, 1,30]|
|NP|87,73|34,60|91,41|+3,68 [2,76, 4,61]|
|FP|84,52|35,12|88,79|+4,27 [3,04, 5,51]|
|Psham|81,72|35,13|87,21|+5,49 [3,76, 7,18]|

M là chênh lệch giữa trung bình lớp đúng và trung bình 24 lớp sai. S là độ lệch chuẩn điểm sai với các lớp được tính đều. D = M/S. Phép tách ΔM = S̅ΔD + D̅ΔS cho hai đóng góp có dấu vào phương sai FP là +104,51% và −4,51% [−9,07, −0,57]. Chúng cộng thành 100% do thành phần thứ hai ngược dấu. Độ giãn của hàng điểm che bớt biến thiên thay vì giải thích phần lớn biến thiên. Chuẩn hóa cả hàng không đổi thứ hạng. M, S, D cần nhãn hậu kiểm và không dùng trong truy hồi.

H1–H4 đạt theo từng CI95 ghép 25 lớp, 10.000 lần seed 42. Chưa hiệu chỉnh đa kiểm định. Đã đối chiếu AP, số nguồn, phương sai M và đồng thuận M với P169. Kiểm tra tiếp liệu các thay đổi do can thiệp CLS có bám theo thay đổi D giữa hai phương pháp trên cùng một sketch. [Khóa](plan.md) · [Số liệu](decision.json) · [Mã kiểm tra](source.json).
