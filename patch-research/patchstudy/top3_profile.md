# Đặc điểm chung của ba patch có AP cao nhất

Từng sketch ViT-B/32, 49 patch sau block 11, chỉ mục photo FP. Mỗi sketch có trọng số bằng nhau. Nếu hạng 3 và 4 hòa, chia đều xác suất cho các ô đồng hạng. Dùng nhãn sau chấm để xác định nhóm. Không huấn luyện hoặc đánh giá thêm bộ chọn.

## Ext-1

14179 sketch, 0 trường hợp đồng hạng tại ranh giới. Kỳ vọng khi chọn đều từ top 3 theo AP là 77.69 so với FP 69.16.

|Đặc điểm|Top 3|Hạng 4–6|46 ô còn lại|
|---|---:|---:|---:|
|Có nét|88.34%|82.50%|30.42%|
|3×3 giữa|57.39%|50.09%|15.82%|
|5×5 giữa|91.21%|87.21%|48.40%|
|12 ô gần FP|87.15%|82.27%|20.40%|
|12 ô có chuẩn vector cao nhất trước L2|83.25%|75.47%|20.66%|
|12 ô attention cao nhất|73.94%|62.35%|21.27%|
|Không head nào xếp nhất|66.10%|77.84%|93.26%|

Trong 12 ô gần FP, xác suất có ít nhất một ô đúng là 96.33%. Nếu lấy đều một ô trong 12, xác suất thuộc top 3 là 21.79%.

## Ext-2

12694 sketch, 2165 trường hợp đồng hạng tại ranh giới. Kỳ vọng khi chọn đều từ top 3 theo AP là 80.20 so với FP 64.69.

|Đặc điểm|Top 3|Hạng 4–6|46 ô còn lại|
|---|---:|---:|---:|
|Có nét|83.50%|77.91%|30.10%|
|3×3 giữa|54.80%|49.31%|15.99%|
|5×5 giữa|88.51%|85.60%|48.58%|
|12 ô gần FP|79.98%|76.62%|20.87%|
|12 ô có chuẩn vector cao nhất trước L2|77.90%|72.20%|21.01%|
|12 ô attention cao nhất|67.03%|56.87%|21.72%|
|Không head nào xếp nhất|69.96%|78.88%|92.88%|

Trong 12 ô gần FP, xác suất có ít nhất một ô đúng là 92.82%. Nếu lấy đều một ô trong 12, xác suất thuộc top 3 là 19.99%.

[Thống kê từng hạng](top3_desc.csv) · [Độ phủ](top3_overlap.csv) · [So sánh với hạng 4–6](top3_pairs.csv)
