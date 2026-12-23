# P04 | Phản chiếu, chẩn đoán cùng 500 sketch P03

Chưa dùng TU. Mỗi lượt nhận một ảnh RGB. Lưu ID photo đúng vào/ra top 200 trong sq_go04/entered_left.json, chỉ số theo thứ tự danh sách gallery (đánh từ 0).

| Chế độ | mAP@all | Đúng trong top 200 |
|---|---:|---:|
|CLIP|29.643|82.402|
|Z|76.489|164.488|
|mirror|76.234|163.598|
|photo_flip|76.449|164.390|
|both_flip|76.203|163.604|
|same|77.534|166.282|
|cross|77.535|166.342|
|query|77.316|166.142|
|photo|76.736|164.592|
|sym|77.564|166.296|
|best|77.609|166.286|
|worst|77.477|166.346|

| best trừ đối chứng | Δ mAP | KTC 95% theo lớp | Δ ảnh đúng top 200 |
|---|---:|---|---:|
|sym|+0.045|[-0.002, 0.097]|-0.010|
|query|+0.293|[0.190, 0.410]|+0.144|
|worst|+0.132|[0.027, 0.252]|-0.060|
|Z|+1.120|[0.486, 1.759]|+1.798|

Loại cách dùng max để giải thích lợi ích thông qua tương tác của hai phép lật. Không khẳng định gì về tư thế vật thể thật.
Không coi phép ghép biến thể đối xứng là cơ chế mới.