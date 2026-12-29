# P698–702 · Cơ hội khi chọn từ và giới hạn của đối chứng dùng nhãn

Hai mẫu phát triển có 40 sketch mỗi lớp, 1.000 và 840 truy vấn. CLIP ViT-B/32 đóng băng, DD cả hai phía, 32.875 token. Thống kê chọn từ theo lớp hay AP chỉ dùng hậu kiểm. Bootstrap ghép theo lớp truy vấn 10.000 lượt seed 42, cố định gallery. Không chấm TU.

[P698](results698.csv) có 53 và 19 sketch không có từ riêng nào trong 32 từ đầu đạt AP trên 20%. Sửa hoàn hảo chỉ nhóm này tăng tối đa 4,693 và 1,992 điểm. Nhóm có từ hữu ích vẫn chiếm 80,09% và 92,19% tổng AP mất. Có từ hữu ích không đồng nghĩa trúng tên lớp. AP và P@200 của bốn đối chứng khớp từng truy vấn với P630 sau khi sửa trục đọc trong báo cáo.

[P699](results699.csv) DD đạt 76,423 / 74,508. Truy hồi chỉ bằng từ đầu đạt 62,228 / 60,078. Cho chọn theo nhãn giữa DD và 32 từ đơn đạt 86,808 / 90,363. [Phân nhóm](parts699.csv) có thiên lệch lấy cực đại.

[P700](results700.csv) chọn bằng nhãn trên một nửa gallery và chấm nửa còn lại, đổi vai và lấy trung bình theo sketch. Mỗi slot được giữ, vector DD giống hệt được chia vào cùng nửa. Không đảm bảo tách hết ảnh tương tự. Lợi thế +10,300 / +14,724 điểm AP, +10,138 / +14,345 P@200. Lợi thế còn khi cố định mẫu số. Vẫn dùng nhãn và thay kích thước gallery.

[P701](results701.csv) mượn danh sách từ của mỗi sketch trong 39 sketch còn lại cùng lớp rồi lấy trung bình. Vì mức phù hợp chỉ phụ thuộc lớp, nếu buộc dùng từ, AP trung bình theo lớp bất biến khi hoán vị các danh sách. Nếu cho chọn DD gốc, danh sách mượn tăng thêm 6,702 / 5,202 điểm so với danh sách riêng.

[P702](results702.csv) với a là AP DD và b là AP từ được chọn, max(a,b) = (a+b+|a−b|)/2. Khi mượn, trung bình a và b không đổi. Nửa chênh tuyệt đối tăng 6,689 / 5,186 điểm. Phần mất vì chọn sai thay đổi −0,013 / −0,016 điểm. Ngay cả chỉ cho chọn giữa hai DD cùng lớp cũng tăng 13,060 / 14,523 điểm so với DD gốc. Chưa chứng minh có cách chọn không nhãn. Không sử dụng chéo truy vấn trong phương pháp.

Chạy report698.py đến report702.py theo thứ tự, cần các tệp NPZ từ P630 và P695. Mã GPU dùng cache abd630. Các đối chứng có nhãn không phải phương pháp đạt 80.

## P703 · Chọn một hạng cố định

Từ cùng dữ liệu P700, cho chọn DD hoặc đúng một vị trí trong top 32. Trên gallery đầy đủ của hai mẫu, lựa chọn tốt nhất cố định là DD. Cho chọn riêng theo lớp thật, mức tăng 0,000 và 0,049 điểm. Chọn riêng theo sketch bằng nhãn vẫn tăng 10,385 và 15,854. Phép thử chỉ bác bỏ chọn vị trí cố định. [Bảng](results703.csv) · [Kế hoạch](p703.md).

## P704 · Vị trí từ mà các cách đọc CLIP đề cử

Giữ DD và từ đầu, thêm các từ được query tự nhiên trên 49 patch, CLS gốc và FP chọn trong top 32 của chính sketch. Chọn phương án theo nhãn trên nửa gallery rồi đổi vai cho mức tăng +4,394 / +4,392 điểm. Khi thay ba vị trí đề cử bằng các hạng do sketch khác cùng lớp đề cử rồi đọc từ ở các vị trí đó của sketch gốc, chênh riêng trừ mượn là +1,866 [0,805, 3,328] / +0,374 [−0,513, 1,197]. Không qua [ngưỡng](p704.md). Tái lập vị trí từ của P697 trên cả hai mẫu, không có khác biệt giữa sắp theo xác suất và logit trong top 32. Đã sửa báo cáo cho đối chứng chỉ gồm DD và từ đầu, đối chiếu trực tiếp từng lựa chọn. [Bảng](results704.csv).

## P705–706 · Lặp lại theo lớp hay cùng xuất hiện?

Chỉ chẩn đoán dùng nhãn. Mỗi sketch có 32 từ đầu DD. Với mỗi từ, đếm có bao nhiêu trong 39 sketch cùng lớp còn lại cũng chứa từ đó. Truy hồi chỉ bằng từ có số đếm cao nhất tăng 14,310 / 15,015 điểm so với chỉ dùng từ đầu nhưng chỉ tăng 0,114 / 0,584 so với DD. CI cho cả hai hiệu với DD chứa 0. [P705](results705.csv).

Gọi A là ma trận nhị phân 39 × 32 ghi nhận từng từ trùng và m là tổng từng hàng. P706 so w = Aᵀ1 với w = Aᵀ(m−1) sau chuẩn hóa tổng trọng số. Mỗi sketch có m từ trùng đóng góp tổng m trong phép thứ nhất nhưng m(m−1) trong phép thứ hai. Tính trên mọi photo. Dùng cột và nhãn của tập phát triển chỉ để chẩn đoán, không dùng truy vấn khác khi suy luận.

Trên mẫu 1.000 / 840, đếm riêng đạt 78,152 / 75,763. Đếm cặp đạt 77,236 / 74,180. Chênh −0,917 [−1,200, −0,668] và −1,583 [−2,263, −0,969]. Chênh so với tráo độc lập các cột cũng âm, −0,563 / −1,517. Không qua [tiêu chí](p706.md). [Bảng](results706.csv). Đối chứng DD và từ đầu theo tần suất khớp AP từng truy vấn với P698 và P705.

## P707 · Số phiếu và số lần trùng từ

Vẫn chỉ hậu kiểm theo nhãn. Mỗi bản vẽ hỗ trợ có m từ trùng chia đều một phiếu trên m từ đó nếu m dương. Điểm 78,692 / 76,620. Chênh so với đếm riêng là +0,540 [0,291, 0,803] và +0,857 [0,328, 1,439]. So với tráo cột +0,343 / +0,729. So DD chênh +2,269 / +2,112, CI trên Ext‑2 là [−0,576, 4,803]. Không qua ngưỡng. Nếu bỏ các trường hợp chỉ trùng một từ, mỗi cách đếm đều kém đi. Cần kiểm tra riêng giá trị của từ xuất hiện một mình, vì bỏ phiếu còn thay đổi tổng trọng số. [Kế hoạch](p707.md) · [Bảng](results707.csv). AP và P@200 của 5 đối chứng trùng từng truy vấn với P706. Chạy report705.py, report706.py, report707.py sau khi có dữ liệu từ cache abd630.
