# P03 | 500 sketch khác, Sketchy Ext-1, 20 mỗi lớp

Đã so ID với mẫu thăm dò, không trùng. Xem pilot03.md, p03-hashes.json.

| Chế độ | mAP@all | Đúng trong top 200 |
|---|---:|---:|
|CLIP|29.643|82.402|
|Z|76.489|164.488|
|shift|76.151|163.294|
|mirror|76.234|163.598|
|scatter|75.167|162.198|
|border|75.302|162.754|
|mix_shift|76.805|164.862|
|mix_mirror|77.316|166.142|
|mix_scatter|76.628|165.232|
|mix_border|76.802|165.552|

| mix_border trừ đối chứng | Δ mAP | KTC 95% theo lớp | Δ ảnh đúng top 200 |
|---|---:|---|---:|
|Z|+0.313|[-0.461, 1.315]|+1.064|
|mix_scatter|+0.174|[-0.991, 1.556]|+0.320|
|mix_shift|-0.003|[-0.991, 1.078]|+0.690|
|mix_mirror|-0.514|[-1.377, 0.360]|-0.590|

Không đủ bằng chứng để quy lợi ích cho vị trí mực cạnh nét. Không chọn augmentation theo điểm của mẫu này.
Tham khảo reading.md; không dùng TU.