# P113b · Cùng cặp sai ở các tầng nào?

**Bác dự đoán chính.** Trên Ext‑1, khi giữ cùng cách đọc FP, chỉ 41,246% [37,264 · 44,935] tổn thất chung còn sai nghiêm ngặt ở B9, B10 và sau attention 11. Hai dự đoán ưu thế của value so với key cũng trượt. Phía photo có một hiệu ứng đáng tách tiếp. Attention 11 làm giảm 2,293 [−3,316 · −1,326] điểm khi giữ nguyên sketch FP. Chưa thể suy ra bỏ attention giúp đầu ra sau MLP.

## Hạng đúng và tổn thất

Một ảnh đúng hạng r có R ảnh cùng lớp trong gallery. Mỗi ảnh sai đứng trước đóng góp 1/(Rr) vào 1−AP. Lấy hạng FP làm gốc. Trong 30,841 điểm mất, các cặp FP, Qproj, QM cùng sai nghiêm ngặt chiếm 23,210 [19,118 · 27,433]. Phân rã theo hạng 1–200, 201–1.000 và sau 1.000 lần lượt là 0,889 · 5,366 · 16,956 điểm. Còn 9,573 điểm nếu yêu cầu sai ở cả B9, B10, A11. Thêm điều kiện sai cả CLIP gốc còn 6,997. Các nhóm lồng nhau. Hòa KD tính riêng. Trọng số theo hạng cũ không ước lượng mức tăng sau can thiệp.

Giữ sketch, thay value của photo bằng trạng thái B10 sửa 3.002.864.328 cặp nhưng làm hỏng 2.612.320.364. Có 565.869 ảnh đúng vào và 519.002 ra top 200. Điểm @200 tăng 1,968 [0,405 · 3,338], toàn bảng chỉ tăng 0,209 [−1,588 · 1,854]. Không giữ cách thay value. Qproj vẫn dẫn đầu 70,186.

## Các bước đo trên cùng đầu đọc

| So sánh | Δ mAP toàn bảng [CI95] | Sửa / hỏng | Đúng vào / ra 200 |
|---|---:|---:|---:|
| B9-B8 | +18.868 [+15.228, +22.625] | 21339750649 / 4978573735 | 874591 / 221112 |
| B10-B9 | +26.092 [+21.469, +30.467] | 13206264919 / 3337028936 | 1041769 / 451865 |
| A11-B10 | -4.966 [-7.189, -3.140] | 1848350925 / 3896418140 | 353794 / 464995 |
| A11-FP | -7.260 [-10.013, -4.539] | 3163531277 / 5264865777 | 549992 / 661805 |
| QA11-Q10 | +0.401 [-0.827, +1.730] | 2029785945 / 2137182932 | 305340 / 285497 |
| PA11-P10 | -2.293 [-3.316, -1.326] | 1849265729 / 2587548585 | 378334 / 422890 |
| QA11-FP | -3.534 [-6.000, -1.062] | 3026497651 / 4807880630 | 539533 / 586150 |
| PA11-FP | -3.247 [-5.404, -1.212] | 2886019520 / 3503395157 | 573605 / 581574 |
| QK-QV | +1.232 [-1.038, +3.859] | 4304107067 / 3035288126 | 538038 / 539012 |
| PK-PV | -1.095 [-2.736, +0.731] | 2594242319 / 3228152693 | 532966 / 582340 |

Các hàng A11 trừ FP đo chiều bỏ MLP. Q và P chỉ thay sketch hoặc photo. Cùng một ảnh chạy một lần theo mỗi cấu hình, không trộn điểm. Nguồn Gandelsman gợi ý tách tác động gián tiếp. Kết quả segmentation của ResCLIP không dự báo ưu thế của key hay value trong SBIR. P114 sẽ tách đường cộng attention khỏi đường đi qua MLP và đo ảnh nguồn riêng. Xem nguồn (tệp cục bộ), [đăng ký](plan.md), [điểm](metrics.csv), [theo lớp](classes.csv), [chênh lệch](paired.json), tổn thất (tệp cục bộ), phân tích sau đo (tệp cục bộ), lỗi mới (tệp cục bộ).

## Kiểm tra và tái lập

Chạy trên 2 T4, 14.179 lượt một sketch, đủ 17.100 photo. So theo ID khớp, kiểm tra A–B–A và từ chối hai sketch đạt. Đảo thứ tự gallery, B8 đổi hai vị trí hòa trong 200 ở phép kiểm 3-0 và hai vị trí trong 512 ở 5-0, không đổi thành viên. Có sai khác phân rã AP tới cỡ 10⁻¹⁶. Kiểm tra tuyệt đối chưa đạt. Không mở tập khác. 142 phần trùng dữ liệu với hai kho trên Kaggle. Bốn cấu hình lặp khớp P112. [Kiểm tra](validation.json) · Toàn bộ và từng phần (tệp cục bộ). Dựng chỉ mục và khởi động 72,9–81,7 giây, bộ nhớ chỉ mục đỉnh 1,78 GB, trung vị 22,8–23,1 ms/sketch cho 16 cấu hình. Bootstrap ghép 25 lớp 10.000 lượt seed 42.

Nhánh research/visual-depth-trace, bản 8f643130. Từ thư mục gốc với phiên Kaggle sạch, chạy Python lần lượt test_counts.py, launch.py --start, pull.py --watch, finish.py, conditional.py và costs.py trong experiments/visual_depth_trace. Giữ gói đã chạy (tệp cục bộ) và lượt lỗi (tệp cục bộ) riêng. Chỉ phân tích trên tập phát triển.


## Khác biệt giữa hai phía

Phân tích bổ sung sau đo sides.json (tệp cục bộ), nhánh research/visual-depth-trace, commit c29226f3, script cross_domain.py. Khi thay riêng một phía, phía còn lại luôn giữ FP. Chênh hiệu ứng attention 11 giữa photo và sketch là −2,695 [−4,819 · −0,738]. Bỏ lần lượt một lớp, ước lượng luôn nằm trong [−2,945 · −2,218]. Riêng photo giảm ở 10.283 sketch và 20/25 lớp. Năm ngoại lệ gồm butterfly, parrot, ray, scissors và volcano. Hiệu ứng MLP giữa hai phía chênh −0,287 [−3,015 · 3,022]. Chưa đủ bằng chứng để phân biệt tác động MLP. Điểm mAP là hàm phi tuyến của toàn bảng nên không suy ra góc giữa hai cập nhật từ tương tác mAP.
