# Đổi danh tính từ đứng đầu khi giữ cố định các giá trị xác suất

22/12/2026 · Ext‑1 phát triển · [Kế hoạch](role_exchangetop-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_bexchangetop.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_exchangetop_report.py) · [Chi tiết](role_exchangetop.txt) · [Cận bản vẽ](role_repeatbudget.txt) · [Mã tính cận](../../../experiments/ext1_pair_replay/role_repeatbudget_report.py)

Trong 35.852 cặp từ 2.499 nguồn có nhiều bản vẽ, hoán vị hai xác suất trên từng sketch, giữ toàn bộ từ còn lại và mọi photo. Hai vị trí được chọn theo từ thắng của chính sketch và từ thắng của sketch kia. Cả hai chiều đều được chấm, kể cả cặp có cùng từ thắng. Lấy trung bình từng nguồn, sau đó cân đều nguồn. Phân loại bản thấp và cao theo AP gốc chỉ phục vụ phân tích. Khi bằng điểm chia đều hai chiều. Các khoảng 95% lấy lại 25 lớp 5.000 lần seed 42.

| Hệ | Bản thấp | Bản cao | Cả hai | Tự đổi hạng 1 với 2 |
|---|---:|---:|---:|---:|
|B1|+6,53|−7,33|−0,40 [−1,39, 0,52]|−5,13|
|W₀|+8,51|−10,51|−1,00 [−2,26, 0,15]|−3,95|
|Z|+5,83|−3,33|+1,25 [0,71, 1,79]|−0,55|

Trên Z, 76,63% cặp khác từ thắng và chiếm 94,00% tổng khoảng cách AP sau khi cân đều nguồn. Sau hoán đổi, một nửa khoảng cách AP tuyệt đối trung bình giảm từ 10,48 xuống 7,84, giảm 2,64 [2,22, 3,11]. Hiệu so với đối chứng tự đổi là +1,81 [1,39, 2,25] về AP trung bình. Đối chứng chưa cân bằng độ sâu của từ được đưa lên. Phép đổi dùng nguồn thật và không đủ điều kiện làm phương pháp. Việc chia theo AP gốc có thể tạo hồi quy về trung bình. Xét đồng thời cả hai bản không cần biết bản nào tốt hơn. Sai số AP tuyệt đối trung bình khi tính trực tiếp so với evaluator dưới 0,0008 điểm.
