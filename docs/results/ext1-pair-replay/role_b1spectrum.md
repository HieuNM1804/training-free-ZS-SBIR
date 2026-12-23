# B1 và W₀ khác nhau ở thứ tự tên hay mức phản ứng của từng ảnh?

22/12/2026 · `research/b1-name-channel` · Nền Git `4922e206` · Chỉ Sketchy Ext‑1 phát triển · [Mốc B1](role_b1inverse.md) · [Kế hoạch](role_b1spectrum-plan.md) · [Hai](../../../experiments/ext1_pair_replay/role_b1spectrum.py) [lượt](../../../experiments/ext1_pair_replay/role_b1spectrum_w.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_b1spectrum_report.py) · [Bảng 16 ô](role_b1spectrum.txt) · [Dữ liệu 1](role_b1spectrum.npz) · [Dữ liệu 2](role_b1spectrum_w.npz).

**Tương tác rõ nhất nằm giữa thứ tự tên phía sketch và dãy đáp ứng phía photo.** Nếu chỉ tăng độ tập trung đồng thời ở cả hai phía, ta bỏ qua tác dụng của việc chọn tên nào được hưởng mức phản ứng lớn của photo. Đây là tác dụng của can thiệp toán học trên mô tả ảnh. Chưa xác định từ nào đúng về ngữ nghĩa hay nền ảnh có chi phối CLIP.

Giữ 601 từ và ViT‑B/32. B1 dùng k=601, β=30. W₀ dùng logit CLIP gốc nhân 100. Chia mỗi phía thành thứ tự 601 tên và dãy 601 giá trị sắp từ lớn xuống nhỏ. Đổi độc lập từng phần trên cùng ảnh, đo đủ 16 ô. Dãy photo ở B1 là đáp ứng tuyến tính đã đổi thang phổ, có thể âm. Dãy ở W₀ là xác suất. Trung bình đóng góp biên qua 24 thứ tự thay, mAP tăng 5,785 từ B1 đến W₀.

| Thành phần đổi | Δ mAP@all [CI95] | Δ mAP@200 [CI95] | Δ tỷ lệ trượt toàn bộ 200 hạng đầu, điểm % |
|---|---:|---:|---:|
| Thứ tự tên sketch |+1,123 [−0,064, 2,302]|+0,795 [−0,575, 2,148]|+0,461|
| Dãy giá trị sketch |+0,434 [−0,110, 0,991]|−0,431 [−0,869, 0,010]|−0,207|
| Thứ tự tên photo |+0,407 [−0,323, 1,239]|−0,143 [−0,560, 0,262]|+0,088|
| Dãy giá trị photo |+3,821 [1,255, 6,440]|+2,740 [0,681, 4,852]|+2,162 [0,936, 3,599]|

Dãy photo là thành phần duy nhất có CI dương riêng ở cả hai độ sâu. Tổng hai dãy trừ tổng hai thứ tự là +2,725 [−0,165, 5,691] và +1,658 [−0,892, 4,235]. Không đạt điều kiện gọi nhóm dãy quan trọng hơn nhóm thứ tự. Các khoảng là bootstrap ghép 25 lớp 5.000 lần seed 42, có điều kiện trên gallery, chưa hiệu chỉnh cho số phép thử.

## Phân rã tương tác +2,629 mAP giữa hai phía

Chọn một thứ tự thay hai phần trong sketch và một thứ tự trong photo. Bốn sai phân bậc hai trong lưới này cộng lại đúng bằng tương tác hai phía. Lấy trung bình trên bốn cách chọn hai thứ tự. Tổng vẫn đúng từng lớp.

| Sketch × photo | Δ mAP@all [CI95] | Δ mAP@200 [CI95] |
|---|---:|---:|
| Thứ tự × thứ tự |+0,019 [−0,518, 0,495]|+0,204 [−0,062, 0,533]|
| Thứ tự × dãy |+1,929 [0,943, 3,057]|+1,375 [0,446, 2,414]|
| Dãy × thứ tự |+0,416 [0,232, 0,623]|+0,214 [0,007, 0,418]|
| Dãy × dãy |+0,266 [−1,084, 1,990]|−0,273 [−1,467, 1,124]|

**Bác bỏ dự báo tương tác giữa hai dãy chi phối.** Tương tác này trừ ba phần còn lại bằng −2,098 [−3,348, −0,877] ở @all và −2,066 [−3,238, −1,000] ở @200. Cả hai dãy vẫn tương tác trong xác suất trượt toàn bộ top 200 với −1,597 điểm phần trăm [−2,207, −1,064]. Việc tăng mAP đồng thời tăng số truy vấn trượt cần [tách mức nền, độ dài và hình dạng](role_b1shape-plan.md).

14.179 sketch, 17.100 photo giữ cả trùng. Mỗi ảnh xử lý độc lập. Bốn góc khớp từng AP gốc. Không điểm nào vượt miền hợp lệ, sai lệch evaluator trên hàng kiểm tra tối đa 2,39 × 10⁻⁷. Lượt khởi tạo mã `5d614df4aff712c38b1665a66d120cebf731702eee921b98dd34b444f6267272` dừng trước khi chấm do cú pháp đối số argsort khi dùng stable. Sau khi ghi rõ dim=1 đã chạy đầy đủ trên hai T4. Không chọn ô trung gian làm phương pháp.
