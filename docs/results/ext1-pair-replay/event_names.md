# Các tên gần nghĩa có giải thích thất bại của tập hai tên?

18/12/2026 · Ext‑1 phát triển · research/semantic-name-redundancy tại e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4. [Kế hoạch](event_names-plan.md) · [GPU](../../../experiments/ext1_pair_replay/event_names_precise.py) · [Dữ liệu](event_names_precise.npz) · [CPU](../../../experiments/ext1_pair_replay/event_names_report.py) · [Bảng](event_names.txt)

**Không đủ bằng chứng để thưởng các tên xa nhau.** [Tập hai tên](distinct_pair.md) mất 1,233 điểm mAP ở [nhóm chiếm 26,00% vị trí đúng](event_cross.md). Nếu các photo sai chỉ khớp nhờ có nhiều tên gần nghĩa, kỳ vọng tên bổ sung trên photo đúng phải khác tên đầu rõ hơn trên đối chứng sai cùng mức điểm. Dữ liệu không vượt điều kiện đặt trước cho cả hai template.

Với mỗi cặp, lấy tích từng tọa độ z, chọn tên w đóng góp lớn nhất. Đo $1-\cos(t_w,t_j)$ với j là tên thứ hai, hoặc lấy trung bình khoảng cách tới mọi tên còn lại theo khối lượng tích của chúng. Tính riêng cho hai template text của mỗi tên. Trừ giá trị nội suy của hai photo sai gần nhất ở hai phía cùng mức log tích z. Giữ đúng [định nghĩa D](event_pair.md). Không chọn tên theo nhãn lớp.

| Nhóm D thấp hơn hoặc bằng nội suy | Chênh trên template sketch và CI95 | Chênh trên template photo và CI95 |
|---|---:|---:|
| Tất cả tên trừ tên đầu |+0,00575 [−0,00471, 0,01675]|+0,00526 [−0,00398, 0,01504]|
| Như trên khi cả ba cặp cùng tên đầu |−0,00009 [−0,00398, 0,00320]|+0,00338 [0,00027, 0,00612]|
| Cân theo thiệt hại precision dương |+0,01330 [−0,00140, 0,02626]|+0,01158 [−0,00041, 0,02256]|
| Chỉ tên thứ hai |−0,00335 [−0,01493, 0,00918]|−0,00168 [−0,01228, 0,00949]|

Hàng đầu bao gồm 13.894 sketch có đối chứng hợp lệ. Khi chỉ xét ảnh nguồn và đối thủ cùng lớp, tên thứ hai ở toàn bộ các trường hợp có đối chứng khác tên đầu hơn một chút, chênh +0,00201 và +0,00216. Riêng nhóm D thấp, dấu đảo lại. Khoảng cách giữa hai embedding CLIP còn phụ thuộc ngữ cảnh template và không xác định chính xác từ đồng nghĩa.

Dùng toàn bộ 17.100 photo để xếp hạng. Phần tính khoảng cách giữa tên dùng 100 nguồn và 100 photo cùng lớp khác lấy mẫu đều không hoàn lại cho mỗi sketch, cân theo số ảnh thực. Tỷ trọng ước lượng của hai nhóm D là 26,006% và 33,576%, so với 26,004% và 33,558% khi đo toàn bộ. Có 13.852 truy vấn nguồn hợp lệ, cân đều 2.486 nguồn. Đã đối chiếu dấu và chênh D theo truy vấn nguồn. Không tìm thấy hòa điểm ở cặp kẹp. Bootstrap ghép 25 lớp 5.000 lượt seed 42, giữ gallery và mẫu đo cố định. Khoảng tin cậy chưa gồm bất định lấy mẫu lại các photo.

[Lượt đầu](../../../experiments/ext1_pair_replay/event_names.py) dừng do sai số cộng dồn vượt 10⁻⁵. Chia tổng thành các khối 512 tọa độ, cộng kết quả các khối ở double. Sai số cao nhất ở các vị trí đối chiếu là 2,68 × 10⁻⁶. Độ chính xác số học chỉ thay đổi trong phép chẩn đoán, không đổi thứ hạng đã chấm.
