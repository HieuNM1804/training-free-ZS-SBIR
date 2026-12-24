# P107 · Cắt đường attention vào MLP cuối làm sketch mất thông tin

**Loại theo [đăng ký trước](plan.md).** Giữ cập nhật attention trực tiếp nhưng chặn MLP cuối thấy nó ở sketch khiến mAP giảm 12,291 điểm, giảm trên 25/25 lớp. Bỏ cả MLP chỉ phía photo lại tăng 5,398 điểm trên trung bình, tăng ở 24/25 lớp. Khác biệt hai phía rất rõ, nhưng chưa biết vì sao. [P108](../P108/plan.md) kiểm tra một nguồn thay đổi thứ tự ưu tiên patch ngay trước attention cuối.

## Thí nghiệm và kết quả

Ký hiệu x là CLS vào block 12, a là cập nhật attention và m gồm LN2, MLP. Đầu ra gốc x+a+m(x+a). Path thay m(x+a) bằng m(x) và giữ a trực tiếp. Pre đọc x+a. Direct bỏ a trực tiếp nhưng vẫn cấp nó cho m. Shuffle tráo kênh của a riêng trên đường vào m. B11 can thiệp cạnh cùng loại sớm hơn một block. Sau đó dùng đúng phép đọc và cosine của CLIP. Q áp dụng riêng sketch, P riêng photo, B cả hai. Mỗi hàng là một lần so vector độc lập. Áp dụng từng biến thể chia sẻ tính toán tiền tố, không tổng hợp điểm.

| Cấu hình | mAP@all | mAP@200 | Δall với CLIP [CI95] | Cặp sửa / hỏng, tỷ | Đúng vào / ra 200 |
|---|---:|---:|---:|---:|---:|
| CLIP | 30,161 | 42,341 | — | — | — |
| Q path | 17,870 | 26,540 | −12,291 [−14,995 · −9,602] | 3,149 / 13,524 | 98.821 / 545.528 |
| P path | 32,128 | 49,548 | +1,967 [−0,057 · 4,027] | 5,807 / 6,559 | 372.982 / 245.120 |
| B path | 23,299 | 33,551 | −6,862 [−9,547 · −4,259] | 5,798 / 12,781 | 187.584 / 423.989 |
| Q pre | 29,378 | 43,313 | −0,782 [−3,481 · 1,692] | 3,800 / 6,245 | 205.810 / 223.407 |
| P pre | 35,559 | 46,233 | +5,398 [3,797 · 6,967] | 8,304 / 3,047 | 298.909 / 158.194 |
| B pre | 36,396 | 46,136 | +6,235 [3,955 · 8,623] | 9,479 / 3,515 | 332.276 / 190.875 |

14.179 sketch × 17.100 photo, đủ 25 lớp Ext‑1. 10.000 bootstrap theo lớp có hoàn lại, seed 42, ghép theo đúng sketch. Đây là khoảng thăm dò từng so sánh. Cặp trong bảng theo thứ tự KD, cả những cặp có hòa bị KD phân thứ tự. Riêng Q path có [phân rã dấu nghiêm ngặt](strict.json), sửa 3.148.538.537 và hỏng 13.523.586.180. 12.482 sketch giảm AP, 1.697 tăng. [Toàn bộ 16 hàng](metrics.csv) · [Từng lớp](classes.csv) · [27 chênh lệch và CI](paired.json).

## Vì sao bác bỏ

* Q path có vẻ sửa chọn lọc 32,338% lỗi xuất hiện qua MLP so với 29,572% lỗi đã tồn tại. Đây là hai khối cùng trọng số 2.762.710 cặp sau ghép lớp × hạng × biên, photo đúng sau 200 và xét đối thủ sai sát trên duy nhất. Nhưng lợi thế 2,766 điểm phần trăm này **thấp hơn tráo kênh 4,027 điểm** [−5,992 · −1,946]. Hiệu tương tác biên so với tráo cũng âm, −0,005412 [−0,007410 · −0,003490]. So với B11 cả hai dương. Phép thử đã khóa đòi hỏi thắng cả hai.
* Với đối thủ sát dưới, Q path phá 70,235% cặp vừa được MLP sửa và 67,467% cặp vốn đã đúng. Tác động chọn lọc gần đối xứng khi sửa và phá. Việc định nhóm bằng dấu trước MLP dễ làm nổi bật một phép đảo ngược bất kỳ. Không thể xem đổi dấu trên nhóm đích là hiểu đúng nguyên nhân. Trong 19.420.090 vị trí có thể quan sát, Q dùng 19.111.658, phần còn lại thiếu đối thủ, hòa hoặc đồng hạng không duy nhất. Bảng đối thủ (tệp cục bộ) · Ghép nhóm (tệp cục bộ) · [Quyết định](gates.json).
* Số cặp sai và AP không đồng nhất. P path làm hỏng nhiều cặp hơn sửa nhưng tăng 127.862 lượt ảnh đúng trong top 200. Khoảng tin cậy Δall chứa 0. B pre có 3,736 trong 6,235 điểm tăng đến từ những photo đúng ban đầu sau 1.000, tính lại phần đóng góp vào AP của cùng ID. Đổi trọng số theo hạng có thể cho kết luận khác đếm cặp.
* Không coi bỏ MLP là đóng góp. [ClearCLIP, ECCV 2024, tr. 9](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06346.pdf) đã thử loại FFN trong dự đoán dày. Đối chiếu [phân rã CLS](https://arxiv.org/abs/2310.05916) và [can thiệp đường truyền](https://arxiv.org/abs/2211.00593). Điều P107 đo thêm là thay đổi biên và hậu quả trên cùng truy vấn qua hai miền. Chưa có bằng chứng quy cho nền, texture hay vị trí từ phép cắt này.

## Kiểm tra và tái lập

Nhánh research/visual-edge-audit, mốc 11d2661a. Mã chạy thực tế gói bất biến (tệp cục bộ) và SHA, môi trường khởi chạy (tệp cục bộ). Mỗi GPU Kaggle T4 offline xử lý một nửa ID sketch theo chỉ số chẵn/lẻ và đủ gallery. Từ RGB, một sketch mỗi lượt qua pipe, worker bị chặn truy cập tệp, nhãn, mạng sau khởi tạo. Từ chối hai sketch. A–B–A đạt. Các truy vấn CLIP khớp P91 từng AP, số trúng, hạng chia đoạn và tổng cặp theo dấu. Đối chiếu 142 đoạn với cả hai summary, không thiếu hay lặp ID. [Xác minh](validation.json) · GPU 0 (tệp cục bộ) · GPU 1 (tệp cục bộ).

Trên 512 ảnh probe, điểm theo ID sai số 0. P_shuffle lệch hai vị trí do hòa khi đảo lại gallery, không đổi thành viên top 200 hay chỉ số KD. Cộng số thực theo thứ tự khác tạo sai số đến 1,11 × 10⁻¹⁶ ở phần AP theo đoạn. Điều kiện tuyệt đối của probe báo false. Giữ kết quả chẩn đoán, không tuyên bố đạt kiểm tra bất biến tuyệt đối. Mỗi GPU tốn khoảng 107,5 giây khởi động và lập chỉ mục, đỉnh cấp phát lúc lập chỉ mục 848.035.840 byte. Trung vị và p95 thời gian gửi nhận cho 16 phép đo cùng một sketch khoảng 20,3 và 22,3 ms. Thời gian chấm cả lượt khoảng 1.257 giây trên hai GPU chạy đồng thời.

Từ <workspace>, lấy đường dẫn $p dưới đây. Chạy lại tổng hợp bằng lệnh cuối. Muốn chạy từ đầu cần notebook Kaggle mới có cùng đầu vào, thư mục P107 trống riêng chứa plan.md y hệt và giữ nguyên đường dẫn đầu vào. Không ghi đè lượt cũ.

```powershell
$p = '.method-worktrees/visual-edge-audit/experiments/visual_edge_audit'
python -B -X utf8 "$p/launch.py" --start
python -B -X utf8 "$p/pull.py" --watch
python -B -X utf8 "$p/report.py"
```
