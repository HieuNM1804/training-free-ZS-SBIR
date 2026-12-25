# P142 · Kết luận đảo chiều khi giữ cả cặp đúng

Ghép theo quan hệ trội hai chiều, kiểm tra 1.600 bài nhỏ bằng liệt kê. Khi xét cả các ràng buộc đang đúng, cận trọng số đều giảm từ CLIP sang FP. FP trừ NP cũng âm, trái dự đoán. Với trọng số hạng, CI của CLIP đến FP chứa 0. Không suy ra FP cải thiện mọi khía cạnh của phân biệt.

|Cặp so sánh|Đều, điểm [CI95]|Theo hạng, điểm [CI95]|
|---|---:|---:|
|CLIP|3.5146 [2.3601, 4.6390]|12.0543 [7.3922, 16.6603]|
|NP|2.2469 [1.4556, 3.0391]|10.0937 [5.8250, 14.9714]|
|Qfix|2.2612 [1.4643, 3.0665]|10.1990 [5.9475, 14.9368]|
|Pfix|2.0959 [1.3394, 2.8692]|9.7434 [5.5425, 14.6227]|
|FP|2.1320 [1.3628, 2.9251]|9.8274 [5.6899, 14.4695]|
|FP − CLIP|-1.3826 [-1.8385, -0.9033]|-2.2268 [-5.1379, 0.4206]|
|FP − NP|-0.1149 [-0.2195, -0.0052]|-0.2662 [-0.8935, 0.3150]|
|Qfix − Pfix|0.1653 [0.0618, 0.2547]|0.4556 [-0.2345, 1.0926]|

Đơn vị là 100 lần khối lượng so sánh theo [kế hoạch](plan.md). Mẫu số trọng số đều bao gồm cả các cặp đúng. Chỉ họ ràng buộc được xét thay đổi. Không dùng làm ước lượng độ tăng mAP hay cận trên cho encoder ảnh. Cận chỉ áp dụng khi mỗi photo có một hàm biến đổi điểm tăng cố định cho mọi sketch.

Sketchy Ext‑1, 14.179 sketch, 153.600 cặp photo lấy có hoàn lại từ 300 cặp lớp. CI95 bootstrap hai đầu lớp 10.000 lượt seed 42 có điều kiện trên mẫu. Tính trên Kaggle sau chấm P128, tách khỏi đường truy hồi. Lưu mã pairs.py, khóa đầu vào trong lock.json và các tổng theo cặp lớp trong agg.npz. Chạy check.py từ workspace để kiểm tra lại, giữ tệp lượt trước liền kề để đối chiếu khi cần.
