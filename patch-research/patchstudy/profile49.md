# Đặc điểm patch có AP cao nhất theo từng sketch

Đọc từng patch sau block 11 bằng phép chiếu FP trên CLIP ViT-B/32. Phía photo luôn dùng FP. Dùng nhãn để đo AP sau khi đã tính điểm toàn gallery. Không có bộ chọn được huấn luyện hoặc thử trong phép phân tích này.

## Chọn mẫu

- Ext-1 có 14179 sketch, 0 trường hợp đồng hạng nhất. Trong 5394 ca vượt FP ít nhất 10 AP có 5394 ca có duy nhất một ô thắng.
- Ext-2 có 12694 sketch, 3332 trường hợp đồng hạng nhất. Trong 6841 ca vượt FP ít nhất 10 AP có 6511 ca có duy nhất một ô thắng.

Bảng dùng nhóm có duy nhất một ô thắng và vượt FP ít nhất 10 điểm AP. Bảng CSV còn có nhóm toàn bộ sketch, chia đều trọng số khi đồng hạng. Mực được tính bằng độ tối trung bình trên ô RGB 32×32, ngưỡng 0,001 trên thang 0 đến 1. Attention là trung bình 12 head của FP ở block 12.

|Đặc điểm|Ext-1|Ext-2|
|---|---:|---:|
|Có nét|88.26%|86.32%|
|Trong 3×3 giữa|57.92%|55.64%|
|Trong 5×5 giữa|90.73%|90.52%|
|Đứng đầu attention|12.64%|11.26%|
|Trong top 5 attention|47.07%|41.84%|
|Nhiều mực nhất|8.92%|8.74%|
|Gần FP nhất theo cosine|8.55%|7.54%|
|Không head nào xếp đầu|63.85%|68.05%|

![Phân bố vị trí](profile49_map.png)

Ô về nhì được xác định theo AP. Khi có nhiều ô về nhì, mỗi ô có phần trọng số bằng nhau. Độ lớn vector đo sau phép chiếu, trước chuẩn hóa L2. Mỗi lần hòa về đặc trưng tính nửa lần. Khoảng tin cậy bootstrap lấy mẫu lại lớp 10.000 lần, seed 42. Phân tích mô tả không xác định bộ phận ngữ nghĩa hay quan hệ nhân quả.

- [about](profile_about.csv)
- [rows](profile_rows.csv)
- [runnerup](profile_runnerup.csv)
- [offset](profile_offset.csv)
- [maps](profile_maps.csv)
- [tests](profile_tests.csv)
