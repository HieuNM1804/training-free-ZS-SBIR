# Sai khác giữa bản vẽ đã có trong đáp ứng patch trước khi chiếu

18/12/2026 · research/within-image-redraw-subspace tại e04f01ef40504c31c564b8cfdf6853175ac83488 · T4 · Ext‑1 phát triển. [Kế hoạch](role_crossed-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_crossed.py) · [Dữ liệu](role_crossed.npz) · [CPU](../../../experiments/ext1_pair_replay/role_crossed_report.py) · [Bảng](role_crossed.txt)

**Trước khi loại bất kỳ hướng nào, bản vẽ khác cùng nguồn ưu tiên đúng nhiều hơn bản đang sai 19,61 [13,89, 26,47] điểm phần trăm trên nhóm lỗi kéo dài.** Sau khi loại riêng hướng CLS, chênh lệch đổi dấu. Khi loại cả hướng tổng của các patch, chênh lệch dương trở lại.

Dùng đúng [mẫu cặp theo chi phí](role_specific.md), 1.024 bộ mỗi sketch cho mỗi seed 42, 43. Kỳ vọng qua mọi bản vẽ j cùng nguồn khác q, với 35.852 cặp bản vẽ không thứ tự. Trong bảng, các tỷ lệ tính theo chi phí lỗi của q. Đáp ứng R gồm cả hệ số attention gốc và value đã trừ trung bình của từng head. Các hướng loại là CLS và tổng thông điệp patch dựa trên query gốc. Hai hướng được trực giao hóa trước khi chiếu.

| Nguồn R | Hướng bị loại | Tỷ lệ ưu tiên đúng trên lỗi kéo dài | Nhóm con chỉ ảnh nguồn sửa |
|---|---|---:|---:|
| q | Không |45,99%|44,53%|
| j | Không |65,61%|66,64%|
| q | CLS của q |55,10%|54,65%|
| j | CLS của j |44,44%|43,32%|
| q | Cả hai của q |49,65%|49,00%|
| j | Cả hai của j |64,84%|65,72%|
| q | Cả hai của j |40,80%|39,15%|
| j | Cả hai của q |72,33%|74,21%|

Đổi q sang j ở cả R và hai hướng chiếu theo hai thứ tự rồi lấy trung bình. Phần do R là **+23,36 [18,26, 29,59]**, phần do hai hướng bị loại **−8,17 [−10,47, −6,23]**, tổng +15,19. Nhóm con cho +25,89 và −9,18. Thành phần của R chiếm ưu thế so với thay hai hướng ở 25/25 lớp. Thí nghiệm chưa tách value khỏi trọng số attention. Không kết luận R của bản khác có thể dùng để giải quyết truy hồi một ảnh. Các lỗi được chọn theo q, nên chênh này đo độ đồng biến với sai sót của q và có thể chứa hồi quy về trung bình.

[Phép thử hình học](role_null.md) kiểm tra vì sao loại riêng CLS đảo dấu chênh. Sai lệch lớn nhất khi tái lập tổng từng lớp của xác suất và biên lần trước dưới 1,5 × 10⁻¹². Bootstrap ghép 25 lớp truy vấn 5.000 lượt seed 42, giữ mọi photo trùng, không làm thay đổi dữ liệu đầu vào.
