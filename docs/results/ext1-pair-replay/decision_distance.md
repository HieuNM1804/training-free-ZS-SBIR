# Đối thủ gần mặt phân cách hơn lại chuyển miền kém hơn

18/12/2026 · Tập phát triển Ext‑1 · research/semantic-decision-distance trên e04f01ef · T4. [Kế hoạch](decision_distance-plan.md) · [GPU](../../../experiments/ext1_pair_replay/decision_distance.py) · [Dữ liệu](decision_distance.npz) · [CPU](../../../experiments/ext1_pair_replay/decision_distance_report.py) · [Bảng](decision_distance.txt)

Trong cùng một ảnh, a là từ có cosine cao nhất, b là từ có cosine cao thứ hai, c tối thiểu hóa chênh cosine với a chia cho khoảng cách Euclid giữa hai vector text. Công thức khoảng cách từ một điểm tới các mặt phẳng quyết định tuyến tính dùng theo [DeepFool, CVPR 2016](https://arxiv.org/pdf/1511.04599#page=3). Không thay đổi ảnh. Chỉ xét những quan sát mà b và c là hai ID khác nhau. Đếm xem b hoặc c vượt a trên ảnh thực sự tương ứng ở miền kia và trừ tần suất cùng hiện tượng trên ảnh khác lớp.

| Hướng | Bảng từ | Quan sát | b vượt a trên nguồn | c vượt a trên nguồn | Hiệu c − b sau trừ lớp khác, điểm % |
|---|---|---:|---:|---:|---:|
|Sketch sang photo|601|1.980|26,97%|20,86%|+2,04 [−4,72, 9,12]|
|Photo sang sketch|601|470|25,86%|13,68%|−5,10 [−20,53, 7,01]|
|Sketch sang photo|33.121|2.612|32,16%|28,48%|−9,61 [−14,41, −5,03]|
|Photo sang sketch|33.121|554|26,37%|19,27%|−11,22 [−19,70, −2,06]|

**Bác bỏ.** Không làm MVP theo khoảng cách biên. Khi b và c khác nhau, chênh cosine gốc của b nhỏ hơn hoặc bằng c, còn khoảng cách text từ a đến b phải nhỏ hơn hoặc bằng đến c. Vì thế thất bại này gợi ý tên gần a có ích cho chuyển miền. Cả hai đại lượng đồng thời thay đổi, chưa thể gán lợi ích cho khoảng cách text. Phải so ở logit được kiểm soát. Tỷ lệ đối thủ thành từ đầu trên bảng hợp có CI của chênh chứa 0.

Bootstrap 25 cụm lớp 5.000 lần seed 42. Cân sketch theo từng truy vấn và photo theo 2.500 nguồn gốc, mỗi nguồn lấy trung bình các sketch của nó. Tất cả ảnh vẫn có mặt trong phần đối chiếu lớp khác.
