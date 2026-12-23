# So sánh công bằng khi thay đổi tỷ trọng lớp

19/12/2026 · Ext‑1 phát triển, CPU phân tích lại dữ liệu T4 · `research/shared-competition-readout`, `research/head-product-marginals` và `research/latent-address-decoding` trên `4922e206`. [Mã](../../../experiments/ext1_pair_replay/role_coaudit_report.py) · [Bảng](role_coaudit.txt) · [Ảnh](role_jointhead.md) · [Từ](role_latentcls.md).

Đo mAP@all trên đủ 17.100 photo, giữ trùng. Đánh giá độ nhạy bằng cách cho trọng số 0 cho câu hỏi của 5 lớp trong thống kê **sau chấm**, lần lượt xét mọi 53.130 tổ hợp. Không thay đổi bất kỳ thứ hạng nào. Các khoảng cực trị mô tả thay đổi tỷ trọng của 25 lớp đã biết, không phải tập kiểm tra độc lập. CI95 dùng bootstrap ghép 25 cụm truy vấn, 5.000 lần seed 42.

| Hiệu mAP | Toàn bộ [CI95] | Lớp tăng | Nhỏ nhất đến lớn nhất trên 20 lớp |
|---|---:|---:|---:|
| Cùng vị trí trừ fixed-prefix 69,389 có 4.096 ảnh seen |+3,254 [0,582, 6,155]|17|+0,555 đến +5,605|
| Cùng vị trí trừ fixed-prefix zero-data 69,159 |+3,484 [2,462, 4,558]|22|+2,520 đến +4,347|
| Cùng vị trí trừ moment C |+0,602 [0,125, 1,100]|16|+0,107 đến +0,981|
| Cùng vị trí trừ R |+0,117 [−0,235, 0,478]|14|−0,198 đến +0,419|
| Cùng vị trí trừ đọc độc lập |+1,370 [0,920, 1,899]|24|+0,910 đến +1,706|
| Giải mã có điều kiện trừ B1 |+9,362 [5,750, 13,436]|22|+5,315 đến +12,017|
| Giải mã có điều kiện trừ B1 × W₀ |+3,497 [0,745, 7,090]|15|+0,273 đến +4,872|
| Giải mã có điều kiện trừ z |+0,151 [0,088, 0,220]|20|+0,090 đến +0,207|

Hai hàng so với B1 và tích bao gồm cả thay đổi từ điển. [Đối chứng B1 trên cùng từ điển](refine_audit.md) đã có ở lần trước. Công thức mới trên z chỉ giải thích hàng cuối. Với thuần ảnh, R đã giữ được sự đồng biến giữa các head bằng một cơ chế khác. Giữ nguyên ngưỡng đã đăng ký, không tăng quy mô thử nghiệm cho các MVP đã loại.

## Hai can thiệp có tác dụng giống nhau ở lớp nào?

Đặt X bằng chênh lệch AP mỗi lớp của dùng chung biến ưu tiên theo địa chỉ trừ dùng các biến độc lập. Y bằng chênh lệch AP mỗi lớp của R trừ [xóa hiệp phương sai chéo head](role_headproduct.md). Hai cặp không trùng đầu đọc, nhưng cùng ảnh và cùng nền tảng CLIP. Chênh lệch trung bình có trọng số X − Y là −0,149 [−0,506, 0,174]. Không dùng khoảng chứa 0 để kết luận tương đương.

Tương quan Pearson X và Y đạt 0,901 [0,684, 0,969], Spearman 0,804. Sau khi trừ xu hướng tuyến tính theo mAP mỗi lớp của B1, fixed-prefix zero-data hoặc z, tương quan từng trường hợp là 0,900, 0,900 và 0,902. Tương quan khi đổi sang mAP@200 là 0,859, khi đổi sang thắng ảnh nguồn là 0,851. Đây là kiểm tra hậu nghiệm cùng bộ. Sự tương đồng cũng có thể do hai công thức dùng cùng bộ value và chuẩn hóa, nên cần kiểm tra vai trò của địa chỉ trong [đối chứng thứ tự](role_jointrank.md).
