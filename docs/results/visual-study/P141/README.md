# P141 · Cặp sai đòi ưu tiên trái chiều

Ghép tối đa trên nhóm đang sai, kiểm tra 2.400 bài nhỏ bằng liệt kê. Cận tăng từ CLIP sang FP, nhưng chỉ đại diện những ràng buộc đang sai. P142 bổ sung ràng buộc đang đúng.

|Cặp so sánh|Đều, điểm [CI95]|Theo hạng, điểm [CI95]|
|---|---:|---:|
|CLIP|0.3955 [0.2547, 0.5416]|1.5930 [0.9295, 2.2838]|
|NP|0.5363 [0.3447, 0.7259]|2.7870 [1.5048, 4.3516]|
|Qfix|0.5967 [0.3828, 0.8103]|3.0631 [1.6854, 4.7123]|
|Pfix|0.5384 [0.3434, 0.7364]|2.8806 [1.5421, 4.4589]|
|FP|0.5923 [0.3768, 0.8082]|3.0933 [1.7008, 4.7459]|
|FP − CLIP|0.1968 [0.0818, 0.3120]|1.5003 [0.6205, 2.7085]|
|FP − NP|0.0560 [0.0099, 0.1060]|0.3064 [0.1084, 0.5220]|
|Qfix − Pfix|0.0582 [0.0222, 0.0922]|0.1825 [0.0385, 0.3206]|

Đơn vị là 100 lần khối lượng so sánh theo [kế hoạch](plan.md). Mẫu số trọng số đều bao gồm cả các cặp đúng. Chỉ họ ràng buộc được xét thay đổi. Không dùng làm ước lượng độ tăng mAP hay cận trên cho encoder ảnh. Cận chỉ áp dụng khi mỗi photo có một hàm biến đổi điểm tăng cố định cho mọi sketch.

Sketchy Ext‑1, 14.179 sketch, 153.600 cặp photo lấy có hoàn lại từ 300 cặp lớp. CI95 bootstrap hai đầu lớp 10.000 lượt seed 42 có điều kiện trên mẫu. Tính trên Kaggle sau chấm P128, tách khỏi đường truy hồi. Lưu mã pairs.py, khóa đầu vào trong lock.json và các tổng theo cặp lớp trong agg.npz. Chạy check.py từ workspace để kiểm tra lại, giữ tệp lượt trước liền kề để đối chiếu khi cần.
