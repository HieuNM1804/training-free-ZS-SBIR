# Tác động của độ khó khi cố định toàn bộ cặp

22/12/2026 · `research/redraw-error-identity` · `4922e206` · [Kế hoạch](role_idproj-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_idproj_report.py) · [Bảng](role_idproj.txt) · [Chuẩn hóa trước đó](role_idnorm.md)

**Bác dự báo hai phần.** Giữ 35.852 cặp thuộc 2.499 ảnh nguồn có nhiều sketch trên Ext‑1. Trong từng nguồn, gán mỗi sketch một tọa độ AP theo W₀ sau trừ trung bình của nguồn. P là phép chiếu lên tọa độ này. Với ma trận U, V gồm căn xác suất tổn thất ở hai hệ, tổng tích vô hướng giữa PU và PV chia cho số bậc tự do bằng tổng các tích chéo của hiệu cặp, với trọng số −Pᵢⱼ/(n−1) khi chỉ duyệt i < j. Giá trị lưu cho mỗi cặp bằng nửa tích vô hướng, nên trọng số trong mã nhân 2. Dùng cùng phép tính để lấy hai chuẩn. Phần trực giao là phép trừ trước bước chuẩn hóa. Mỗi nguồn trọng số bằng nhau. Các số trong bảng là 100 lần cosine, không phải AP.

| B1 và z | Ảnh đúng | Ảnh sai | Lớp sai | Ảnh sai trừ ảnh đúng [CI95] |
|---|---:|---:|---:|---:|
| Tất cả |58,48|50,27|67,91|−8,21 [−13,79, −1,64]|
| Theo AP của W₀ |72,84|57,58|72,82|−15,26 [−20,00, −8,96]|
| Vuông góc AP của W₀ |39,93|45,35|64,56|+5,42 [−0,66, 11,51]|
| Vuông góc trục ngẫu nhiên, kỳ vọng trước chuẩn hóa |58,56|50,32|67,98|−8,24 [−13,78, −1,71]|

Một chiều AP của W₀ giữ 70,20% tổng tích vô hướng của biến động ảnh đúng, 46,31% ảnh sai và 43,80% lớp sai. Đó là tỷ phần hiệp biến, không phải tỷ phần tổn thất có thể thu lại. Cả B1/W₀ và W₀/z có cùng dấu. Dùng hai chiều AP của chính B1 và z thì phần dư đổi thành +12,47 [6,66, 18,21], phụ thuộc vào lựa chọn trục. Giữ kết luận theo thiết kế chính. Vì cả ba hệ dùng chung CLIP, không xem AP là biến ngoại sinh. Không dùng nguồn hoặc nhãn để thay đổi truy vấn.
