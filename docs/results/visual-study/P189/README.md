# P189 · Đổi hướng một phía không tái lập tác động của hai MLP

Tổng chênh lệch biên lớp giữa các bản vẽ cùng nguồn tăng 0,18071 qua MLP 10 và 11. Với các cặp P188 chọn bằng Psham, Shapley cho phần do góc +0,09958 [0,08125, 0,12067], độ dài hiệu sketch +0,02763 và độ dài tương phản photo +0,05350. Phần góc trừ tổng hai phần độ dài +0,01845 [0,00942, 0,02731]. Đơn vị là cosine. Bootstrap ghép 25 lớp, 10.000 lượt seed 42.

Khi cố định hướng photo trước từng MLP, phần đổi hướng sketch ở MLP 10 là +0,00873 và ở MLP 11 là −0,00283 [−0,01110, 0,00389]. Chọn cặp theo CLIP gốc cho −0,02618 ở MLP 11. H1–H3 đạt, H4 và H5 trượt. Bỏ diễn giải do đổi riêng hướng sketch. Thành phần tương tác +0,12098 phụ thuộc hệ tọa độ giữa hai tầng. Cần kiểm tra thay đổi xếp hạng bên trong mỗi tầng, nơi phép quay chung triệt tiêu.

Ext‑1 sau chấm. Hai nhóm dùng 10.490 và 6.093 cặp. Sai số tái dựng bốn biên của P188 dưới 1e−9 theo lớp. Chạy audit.py từ image P166 trên Kaggle và check.py với tổng P188. [Khóa](plan.md) · [Kết quả](decision.json) · [Xác minh](source.json)
