# Tên đầu mang thông tin về nguồn, nhưng chọn tên theo nguồn có giúp AP theo lớp?

23/12/2026 · Ext‑1 phát triển · `research/source-excluded-kernel` trên `4922e206`. Phân tích CPU trên kết quả B1 (T4 0) và Z (T4 1) đã lưu. Không thay đổi suy luận. Toàn bộ lựa chọn dùng nguồn hay nhãn trong báo cáo này chỉ có giá trị chẩn đoán. Giữ gallery 17.100 photo kể cả ảnh trùng. Bootstrap 5.000 lần theo 25 lớp với seed 42, cố định gallery.

## 1. Trùng tên sau khi cố định lớp

[Kế hoạch](role_sourceidentity-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_sourceidentity_report.py) · [Số liệu](role_sourceidentity.txt). Mỗi lớp và mỗi nguồn trong lớp có trọng số bằng nhau. Chỉ phép so cặp giới hạn ở 2.499 nguồn có từ hai bản vẽ. B1 đọc photo theo đáp ứng tuyến tính từng tên, Z dùng xác suất. Xác suất trùng tên đầu theo %, hiệu theo điểm phần trăm.

| Hệ | Cặp | Cùng nguồn | Khác nguồn cùng lớp | Chênh [95%] |
|---|---|---:|---:|---:|
| B1 | sketch với sketch | 38,20 | 30,44 | 7,76 [5,74, 10,06] |
| B1 | sketch với photo | 33,72 | 31,60 | 2,12 [0,69, 4,13] |
| Z | sketch với sketch | 23,37 | 17,35 | 6,02 [4,67, 7,45] |
| Z | sketch với photo | 17,66 | 15,84 | 1,82 [0,98, 2,69] |

Bốn p sau hiệu chỉnh Holm đều 0,0008 trên 5.000 lượt tráo. Thông tin về nguồn còn thấy được giữa hai miền. Không thể đọc tỉ lệ các hiệu như phần trăm hình dạng bị mất. Tần suất tên trong mỗi miền khác nhau, chưa tách được tư thế, phong cách người vẽ và nền.

## 2. So hai ảnh tham chiếu

[Kế hoạch](role_sourcebenefit-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_sourcebenefit_report.py) · [Số liệu](role_sourcebenefit.txt). Cố định tập tên có thể đo cho từng sketch gồm tên thứ hai và tên đầu khác do bản vẽ chung nguồn đề xuất. Dùng xác suất gốc, đổi tên đầu với tên ảnh tham chiếu nếu có trong tập, còn lại giữ nguyên. Hợp hai phép đo lệch tối đa 0,029 điểm AP ở phần giao, ưu tiên evaluator gốc. Trên 14.179 truy vấn, so ảnh thật với kỳ vọng trên 99 ảnh nguồn khác cùng lớp. Danh sách đề xuất có dùng nguồn ngay cả ở nhánh đối chứng. Phép so chỉ cô lập tác dụng của **ảnh tham chiếu** trong danh sách đã cho.

| Hệ | Δ AP khi dùng ảnh thật | Δ AP khi lấy ảnh khác | Hiệu [95%] |
|---|---:|---:|---:|
| B1 | +4,743 | +4,534 | +0,210 [0,077, 0,345] |
| Z | +3,598 | +3,401 | +0,197 [−0,104, 0,611] |

## 3. Vì sao nhóm đổi sang hai tên khác nhau cho hiệu lớn?

[Kế hoạch](role_sourceevents-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_sourceevents_report.py) · [Số liệu](role_sourceevents.txt). Khi chỉ còn 1.549 sketch B1 và 1.235 sketch Z có thể đổi sang tên khác ở cả hai phía, chia đều trọng số theo sketch cho hiệu +6,128 và +5,518. Cách lọc này ưu tiên các tên photo phổ biến. Nếu tên thật xuất hiện ở 90 ảnh và tên khác ở 10 ảnh, tên thật đối đầu với tên khác ở cả 90 trường hợp, chiều ngược lại chỉ có 10. Ngay khi gán ngẫu nhiên ảnh nguồn trong lớp, tỉ số giữa kỳ vọng tổng hiệu và kỳ vọng số sketch đủ điều kiện đạt +6,204 và +5,640. Đây là tỉ số hai kỳ vọng, chưa phải kiểm định hiệu ứng đã điều chỉnh.

Đếm đủ từng cặp giữ xác suất gốc 1/99. Khi tráo đều vai trò trong lớp, 90 × 10 và 10 × 90 triệt tiêu nhau. Đo lại trên dữ liệu thật. Mỗi ô là đóng góp trên toàn tập, điểm AP. Trường hợp còn lại bằng 0 theo định nghĩa.

| Biến cố | B1 | Z |
|---|---:|---:|
| Chỉ nguồn thật đổi được | +0,683 | +1,139 |
| Chỉ nguồn đối chứng đổi được | −0,486 | −0,933 |
| Đổi sang hai tên khác nhau | +0,012 [−0,010, 0,035] | −0,009 [−0,025, 0,004] |

Hai tên khác nhau chỉ xuất hiện ở 1,514% và 0,691% cặp. Kể cả được biết AP để chọn trong hai tên trên đúng các cặp này, mức tăng so với đối chứng trên toàn tập chỉ +0,072 và +0,013. Bác bỏ giả thuyết dùng lợi thế nguồn trong nhóm này để giải thích một bước nhảy lớn. Đây là giới hạn của phép chọn đã đo, không ràng buộc cách biểu diễn khác. Thiết kế sau cần đo phần bằng chứng phân tán ở chính một sketch, xem [đối chứng đã đăng ký](role_posttwo-plan.md).

## Kiểm tra tái lập

[Đếm trực tiếp trên dữ liệu nhỏ](../../../experiments/ext1_pair_replay/role_sourceidentity_check.py) khớp 50 bộ số quan sát và 250 cặp phép tráo độc lập. Khi kiểm tra ghép sketch với photo phải giữ nguyên sketch và tráo photo theo nguồn. Phiên bản kiểm tra ban đầu tráo luôn cả sketch trong phép này nên thất bại, đã sửa bài kiểm tra và giữ nguyên công thức phân tích. Ba báo cáo đều được đăng ký trong [bộ kiểm tra](../../../experiments/ext1_pair_replay/verify_address.py). Các đối chứng là kết quả thăm dò trên Ext‑1. Chưa có kiểm chứng độc lập cho một cơ chế sửa CLIP mới từ các tương quan này.
