# MLP 11 giúp cả chọn vị trí lẫn đọc nội dung

**Bác bỏ giả thuyết chính.** Dùng key trước MLP 11 để chọn vị trí và value sau MLP 11 để mang nội dung cho cả hai miền chỉ đạt **65,590 mAP**, giảm 3,569 [−4,709, −2,451] so với fixed-prefix thông thường. Đây là ứng viên đã chọn trước. Không đổi vai đối chứng. Xem [kế hoạch và công thức](kv-protocol.md).

## Bốn trường hợp

Mỗi ảnh đi qua cùng encoder đóng băng. Chỉ thay trạng thái đầu vào của phép tính K hoặc V ở lần đọc 49 patch. Cột nguồn cho biết tỷ lệ tìm lại đúng ảnh mẫu trong top 10 trên toàn gallery, dùng kỳ vọng khi đồng điểm. AP vẫn theo evaluator chuẩn.

| Đường key | Đường value | Ký hiệu | mAP | P@100 | Nguồn top 10 (%) |
|---|---|---|---:|---:|---:|
| Trước MLP | Trước MLP | 00 | 61,899 | 74,200 | 4,330 |
| Sau MLP | Trước MLP | 10 | 66,696 | 76,864 | 4,112 |
| Trước MLP | Sau MLP | 01 | 65,590 | 75,550 | 3,985 |
| Sau MLP | Sau MLP | 11 | **69,159** | 76,854 | 3,759 |

## Vai trò của từng đường

Gọi $Y_{ij}$ là AP ở từng góc, i mô tả key, j mô tả value. Mức đóng góp trung bình của key là $[(Y_{10}-Y_{00})+(Y_{11}-Y_{01})]/2$. Tương tự cho value khi hoán vị hai chỉ số. Hai hạng cộng đúng bằng thay đổi từ 00 đến 11 trên từng truy vấn.

| Đường thay đổi | Khi đổi trước [95%] | Khi đổi sau [95%] | Trung bình hai thứ tự [95%] |
|---|---:|---:|---:|
| Key | +4,797 [3,603, 6,097] | +3,569 [2,451, 4,709] | **+4,183 [3,069, 5,396]** |
| Value | +3,692 [1,517, 5,879] | +2,463 [0,553, 4,392] | **+3,077 [1,043, 5,122]** |

Tổng cộng +7,260 [4,529, 9,989]. Tương tác $Y_{11}-Y_{10}-Y_{01}+Y_{00}$ là −1,229 [−1,761, −0,679], đã được chia đôi trong công thức. Không cộng thêm lần nữa. Ở đây đổi một đường sau khi đã đổi đường kia mang lại lợi ích nhỏ hơn đổi riêng từng đường. AP là hàm phi tuyến của thứ hạng. Không thể kết luận hai đường lưu cùng thông tin hay có một số điểm có thể lấy lại bằng cách loại tương tác.

Mức tăng trung bình của key lớn hơn value 1,106 điểm, khoảng [−0,775, +3,022] chứa 0. Chưa chứng minh key quan trọng hơn value. Việc chọn vị trí ở đây đo qua tác động của trọng số đọc tới thứ hạng. Chưa có ground truth định vị vật thể. Tỷ lệ nguồn trong top 10 từ 00 đến 11 giảm 0,571 điểm phần trăm [−1,172, +0,029], chưa thể khẳng định giảm ổn định ở riêng bước MLP này.

## Đối chứng theo miền

Chỉ đổi sketch sang 01 đạt 67,377 mAP, giảm 1,782 [−2,594, −1,055]. Chỉ đổi photo sang 01 đạt 67,489, giảm 1,670 [−2,386, −1,006]. So với tham chiếu lịch sử 69,389, ứng viên 01 trên cả hai phía giảm 3,799 [−7,334, +0,015]. So với B1 đúng prompt giảm 3,212 [−7,467, +1,671]. Không dùng hai tham chiếu này trong trích đặc trưng.

## Phạm vi kết luận và tái lập

[ResCLIP](https://arxiv.org/abs/2411.15851) cho thấy vai trò của tương quan ở các tầng giữa trong phân đoạn. Ở đây thử một thay đổi nhỏ cho SBIR tại một cặp trạng thái kề nhau. Đối chứng chứng minh lợi ích của cả hai đường đầu ra MLP trên thước đo truy hồi theo lớp, không kiểm chứng lại cả hệ ResCLIP. Không tiếp tục thay tầng hay trộn các bản đồ.

Kaggle 2 × Tesla T4, Sketchy Ext‑1, nhánh research/penultimate-key-value, mã nền e04f01ef40504c31c564b8cfdf6853175ac83488. Trạng thái 00 và 11 khớp chính xác đặc trưng đã lưu trên mọi ảnh. Đã kiểm tra đúng từng AP, P@100, hạng và đồng hạng nguồn, cosine với nguồn của 14.179 truy vấn. 17.100 photo giữ thứ tự và số lần xuất hiện. Khoảng 95% ghép cặp theo 25 lớp, 5.000 lần seed 42, chưa hiệu chỉnh cho các hướng nghiên cứu trước. Chỉ dùng tập phát triển.

[Điểm](kv.csv) · [Đối chiếu](kv-contrasts.csv) · [Trích đặc trưng](../../../experiments/ext1_visual_error_audit/mvp/kv.py) · [Tính hạng](../../../experiments/ext1_visual_error_audit/mvp/kv_eval.py) · [Kiểm tra](../../../experiments/ext1_visual_error_audit/kv_report.py) · [Bản kê đối chứng](results/kv-base.json) · [Bản kê can thiệp](results/kv-transfer.json) · [Cách chạy lại](reproduce-readout.md)
