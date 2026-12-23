# Một tên có thể chi phối gần hết điểm của cặp đúng

18/12/2026 · Sketchy Ext‑1 phát triển · research/lexical-refinement-invariance trên e04f01ef · Tesla T4. [Thiết kế](refine_pivotal-plan.md) · [GPU](../../../experiments/ext1_pair_replay/refine_pivotal.py) · [Đầu ra](refine_pivotal.npz) · [CPU](../../../experiments/ext1_pair_replay/refine_pivotal_report.py) · [Bảng từng lớp](refine_pivotal.txt)

Sau khi tính điểm, với mỗi sketch tìm tọa độ đóng góp lớn nhất trong tích với chính ảnh đã được dùng để vẽ. Tìm trên đủ 33.121 tọa độ, không truyền tên lớp. Trừ đóng góp của tọa độ này khỏi tất cả tích của cùng sketch để đo AP phản thực. Làm riêng cho tọa độ mạnh thứ hai. Giữ các thừa số chuẩn hóa và mọi ảnh trùng. Đây là chẩn đoán biết ảnh nguồn. Không sử dụng phản thực để trả kết quả tìm kiếm.

| Tọa độ bị trừ | Tỷ lệ trung bình trong tích với ảnh nguồn | mAP còn lại | Mức mất và CI95 |
|---|---:|---:|---:|
|Không có| |78,014| |
|Đứng đầu|72,42%|53,998|24,015 [16,233, 32,719]|
|Đứng thứ hai|10,43%|76,639|1,375 [0,948, 1,812]|

Chi phí mất từ đứng đầu lớn hơn mất từ thứ hai **22,64** [14,75, 31,48] ở toàn tập, chênh dương ở 25/25 lớp. Việc chọn từ theo ảnh nguồn có chủ đích tìm tọa độ lớn, nên đây là độ nhạy có điều kiện. Không suy ra mọi truy vấn đều phụ thuộc vào đúng một từ.

## Tên trùng đúng nhãn chiếm bao nhiêu?

Chỉ sau khi lưu các kết quả, giải mã BPE và đối chiếu từ đứng đầu của cặp nguồn với chuỗi nhãn, chuyển gạch dưới thành khoảng trống. Đóng góp quy về 14.179 truy vấn theo đơn vị điểm mAP. Cột cuối đo tổn thất khi trừ từ đầu ở nhóm này.

| Tọa độ đứng đầu | Số sketch | Đóng góp vào mức +3,346 so với tích | Mất khi trừ |
|---|---:|---:|---:|
|Từ bổ sung trùng nhãn|928|+1,612|1,153|
|Tên có sẵn trùng nhãn|8.686|+0,534|21,968|
|Từ bổ sung khác nhãn|899|+1,149|0,116|
|Tên có sẵn khác nhãn|3.666|+0,052|0,779|

Chỉ 928 truy vấn ở 4 lớp có tọa độ đầu là một tên mới trùng nhãn. Khi trừ đúng đóng góp này ở đúng nhóm đó, chênh với tích cũ vẫn **+2,193** [0,411, 4,840]. Không thể lấy 1,612 điểm của cả nhóm làm tác dụng nhân quả của một từ. Phép kiểm tra không loại hết các từ đồng nghĩa hoặc tên nhãn đứng hạng thấp hơn. Không chứng minh khái quát tới lớp không có tên. Bootstrap cụm lớp 5.000 lần, seed 42. Những hiệu chỉ dựa trên vài lớp có độ bất định cao.

Ở windmill, từ windmill đứng đầu trên 49,5% cặp nguồn. Trừ từ đầu mỗi cặp làm mất 16,83 điểm trong lớp. Ở volcano, hai con số là 42,3% và 2,22 điểm. Cả hai lớp đều tăng mạnh so với tích cũ, nhưng chỉ trường hợp đầu thể hiện độ nhạy lớn với một từ. Ở ray, từ đứng đầu phổ biến nhất là stingray với 25,6% còn ray chỉ 0,21%. Tên sẵn trong từ điển chưa bảo đảm hai miền sử dụng nó cùng nghĩa.

[Đối chứng cùng hướng](refine_audit.md) cho thấy ngoài việc chọn từ, độ dài vector cũng có thể tạo ra chênh mAP dù thứ tự từ trong từng ảnh không đổi.
