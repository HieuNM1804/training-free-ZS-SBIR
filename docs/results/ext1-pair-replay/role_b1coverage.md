# z có cải thiện khi B1 đã có tên đúng hay không?

22/12/2026 · Sketchy Ext‑1 phát triển · Nền `4922e206`. [Biểu đồ đổi nhóm lớp](role_b1plot.html) · [Đối chiếu hậu nghiệm](role_b1coverage-plan.md) · [Chỉ số tên sau chấm](role_b1coverage.json) · [Tạo chú thích](../../../experiments/ext1_pair_replay/b1_names_after.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_b1coverage_report.py) · [Bảng](role_b1coverage.txt).

**Trên 18 lớp đã có tên khớp chính tả trong 601 từ, z gần như ngang W₀.** Trên 6 lớp chỉ khớp sau khi thêm 32.520 từ, z hơn W₀ 14,42 điểm nhưng thấp hơn cách cho trọng số đều U 3,78 điểm. Mức trung bình toàn bộ không thể hiện hai tác dụng trái chiều này. Chia nhóm theo chính tả chỉ để phân tích sau khi chấm, không dùng tên benchmark để xây từ điển, điều chỉnh prior hay chọn thuật toán.

| Nhóm theo chính tả | Số sketch | B1 | W₀ | B1 × W₀ | U | z | z trừ B1 × W₀ [CI95] |
|---|---:|---:|---:|---:|---:|---:|---:|
| 18 lớp có sẵn |10.214|73,870|81,997|81,184|76,893|81,928|+0,743 [−0,210, 1,780]|
| 6 lớp chỉ có sau mở rộng |3.412|50,251|49,628|52,348|67,827|64,051|+11,703 [2,242, 22,738]|
| 1 lớp vắng tên trùng |553|89,673|91,722|92,017|89,162|91,874|−0,143|

Đơn vị mAP@all. Ở 18 lớp, z trừ W₀ bằng −0,070 [−0,905, 0,706]. Ở 6 lớp mới, z tăng so với mốc tích trên 4 lớp. Ba lớp windmill, volcano và bell đóng góp ròng 2,829 trong 3,346 điểm tăng toàn bộ. Đó là 75,08% tổng các phần tăng dương trước khi trừ những lớp bị giảm. Cả ba tình cờ nằm chung một phần trong [lần bỏ nhóm cũ](role_wordpart.md). Nhóm đó còn bao gồm một phần của 601 tên gốc. Do đó cần kiểm tra lại.

## Hai lần chia mới chỉ trong phần mở rộng

`research/b1-independent-vocabulary-audit` · [Kế hoạch](role_b1fold-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_b1fold.py) · [GPU seed 44](../../../experiments/ext1_pair_replay/role_b1fold_44.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_b1fold_report.py) · [Bảng](role_b1fold.txt) · [Seed 43](role_b1fold.npz) · [Seed 44](role_b1fold_44.npz).

Hai hoán vị seed 43 và 44 trên 32.520 từ, mỗi lần chia 8 nhóm bằng nhau trước khi dùng nhãn. Giữ đủ 601 tên gốc, bỏ luân phiên một nhóm 4.065 từ rồi tính lại phân bố từng ảnh từ cùng logit CLIP. Giữ tỷ số prior của từ còn lại như cũ. Có 16 lượt chấm độc lập cùng gallery 17.100 photo, không loại bản trùng hoặc biến đổi ảnh. Chỉ sau khi xếp hạng toàn bộ mới đánh dấu nhóm chứa tên trùng chính tả. Không gộp các dự đoán. Các số sau là chênh mAP của z so với B1 × W₀ trong từng lớp, trung bình qua các lần kiểm tra.

| Lớp | Đủ từ | Bỏ nhóm chứa tên | Bỏ nhóm khác | Chênh hai cách bỏ |
|---|---:|---:|---:|---:|
| windmill |+27,02|−0,93|+27,62|28,54|
| bell |+15,56|+3,38|+15,55|12,18|
| volcano |+30,99|+27,02|+31,05|4,03|
| airplane |−1,55|−1,80|−1,40|0,39|
| cup |+1,51|+1,48|+1,46|−0,02|
| ray |−0,31|−0,44|−0,86|−0,43|

Cả hai lần chia cho cùng thứ tự độ nhạy windmill > bell > volcano ở @all. Trên sáu lớp, mức tăng so mốc tích là +4,232 [−0,819, 13,349] khi bỏ nhóm chứa tên và +11,756 [2,200, 22,925] khi bỏ nhóm khác. Hiệu ghép là +7,524 [0,573, 17,165] ở @all và +8,392 [0,011, 17,964] ở @200. Khoảng rộng và sát 0 ở @200. Khoảng ghép 5.000 lần seed 42 lấy lại sáu lớp, có điều kiện trên hai cách chia, không hiệu chỉnh cho việc hình thành giả thuyết từ phân tích cũ. Hai lần chia là đối chứng trên cùng tập phát triển.

Khi lấy kỳ vọng theo mọi phân hoạch, hiệu so sánh đo thay một từ ngẫu nhiên bằng tên đang xét trong nhóm bị bỏ, giữ số phần tử cố định. Đã xác nhận đẳng thức bằng duyệt hết phân hoạch nhỏ với hàm phi tuyến. Hai hoán vị không đủ để suy ra tác dụng riêng chính xác của từng tên trong tập đầy đủ. Kiểm tra riêng từ dẫn đầu trên cặp nguồn ở [đợt trước](refine_pivotal.md) cũng cho độ nhạy của volcano thấp hơn windmill. Chưa biết từ đồng nghĩa, bối cảnh hay dấu hiệu thị giác nào giữ được lợi thế của volcano.

**Hệ quả.** Phải so với W₀ và B1 × W₀ ở cùng nhóm độ phủ, đồng thời kiểm tra tác dụng của việc đổi từ vựng. Không thể dùng việc z vượt B1 gốc để kết luận phương pháp mới sửa được lỗi thị giác của CLIP. [Ren và cộng sự](https://aclanthology.org/2023.findings-acl.610/) đã xét độ ổn định khi mở rộng từ vựng CLIP. Đối chứng ở đây đo ảnh hưởng lên thứ hạng truy hồi của hai miền. Độ nhạy với từ điển tự nó chưa phải đóng góp mới cho phương pháp.
