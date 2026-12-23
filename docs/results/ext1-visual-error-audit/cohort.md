# Những photo nào đóng góp vào mức thay đổi mAP?

**Phát hiện đáng giữ.** Khi chuyển từ căn có dấu toàn ảnh sang gộp theo vị trí riêng ở sketch, mAP tăng **0,988 điểm**. Nhóm 10% photo sai đã thường gây lỗi theo từng cặp lớp đóng góp **+1,637** điểm. Các photo sai ngoài nhóm đóng góp **−0,649** điểm. Tổng hai phần khớp mức thay đổi mAP. Khoảng đồng thời của phần ngoài nhóm chứa 0. Chưa thể kết luận phần này luôn giảm trên lớp khác.

## Cách định nghĩa nhóm

Mỗi lớp có hai nửa nguồn, mỗi nửa 50 ảnh nguồn. Với từng lớp sketch và từng lớp photo khác nó, xác định 10% hàng photo sai theo chi phí mất AP lớn nhất của **fixed-prefix zero-data** ở nửa A. Đo trên các truy vấn nửa B rồi hoán đổi. Nhóm cố định được dùng lại cho mọi phương pháp. Không chọn lại nhóm bằng kết quả một phương pháp mới. Đây là phép phân tích sau khi đã có thứ hạng [theo kế hoạch](cohort-protocol.md), không đưa nhãn hoặc truy vấn khác vào mô hình.

Tính song song hai cách chọn khác. Nhóm sai chung lấy những photo thường gây lỗi cho 23 lớp truy vấn còn lại. Nhóm ảnh đúng khó tìm lấy 10% ảnh thường bị bỏ sót cho chính lớp đó. Các nhóm có thể chồng nhau hoặc gán chi phí về hai phía của cùng một cặp. Không cộng kết quả giữa các cách chọn.

Ở phiên bản cân bằng nguồn, tái tạo đúng ba tỷ phần cũ 35,641%, 25,986% và 18,229% của [phân tích trước](burden.md). Dùng trọng số đều theo từng truy vấn để khớp mAP chính thức, ba tỷ phần ở fixed-prefix là 35,396%, 25,913% và 18,009%. Chúng có cùng nhóm photo, khác mẫu số và cách lấy trung bình.

## Đối chiếu phần trong và ngoài nhóm

Với một cặp đúng–sai bị đảo, gán cho ảnh sai chi phí $1/(Pr_j)$, với P là số ảnh đúng, $r_j$ là hạng ảnh đúng thứ j. Tổng trên ảnh sai bằng $1-\mathrm{AP}$. Đo mức giảm chi phí trên các ảnh trong nhóm đã khóa và trên phần bù. Bảng dùng nhóm 10% photo sai theo cặp lớp. Mọi số trong bảng là điểm mAP. Mức dương nghĩa là lấy lại được AP.

| Phép thay | Δ tổng | Trong nhóm | Ngoài nhóm | Vượt mức theo tỷ lệ cũ [95%] |
|---|---:|---:|---:|---:|
| Chuẩn cột tĩnh trừ fixed | +1,082 | +0,547 | +0,535 | +0,164 [+0,050, +0,291] |
| Chuẩn theo ảnh trừ tĩnh | −0,048 | −0,013 | −0,035 | +0,004 [−0,016, +0,021] |
| Căn có dấu toàn ảnh trừ tích ngoài thô | +1,040 | +0,879 | +0,162 | +0,511 [+0,272, +0,830] |
| Moment ở sketch trừ căn có dấu toàn ảnh | +0,988 | +1,637 | −0,649 | +1,304 [+0,840, +1,877] |

Cột cuối trừ đi mức kỳ vọng nếu chi phí ở mọi ảnh giảm theo cùng tỷ lệ. Ví dụ ở dòng cuối, nhóm chiếm 33,66% chi phí trước khi thay nên kỳ vọng nhận +0,332 điểm. Quan sát thực tế +1,637, vượt kỳ vọng +1,304 điểm sau khi tính trước làm tròn. Khoảng 95% của cột cuối dùng Bonferroni cho 12 đối chiếu đã định trước, 50.000 bootstrap theo 25 lớp, seed 42. Tổng trong bảng có thể lệch 0,001 do làm tròn.

Với nhóm sai chung, dòng cuối có mức vượt +1,084 [+0,713, +1,552]. Với nhóm ảnh đúng khó tìm, hiệu là −0,070 [−0,287, +0,148]. Không phép thay nào trong bốn cặp vượt kỳ vọng một cách rõ ràng ở nhóm ảnh đúng khó tìm. Điều này không đồng nghĩa với việc chưa từng tìm được thêm ảnh đúng.

[Khoảng bổ sung](cohort-complement.csv) được tính sau khi thấy các hiệu đầu tiên, Bonferroni cho 24 phần trong và ngoài nhóm. Ở dòng cuối, phần trong nhóm sai theo cặp lớp có khoảng [+0,918, +2,457] và ngoài nhóm [−2,284, +0,707]. Phần cải thiện tập trung có cơ sở tốt hơn nhận định về tác hại ngoài nhóm. Với chuẩn cột tĩnh, cả trong [+0,367, +0,756] và ngoài [+0,168, +0,933] đều dương.

## Ý nghĩa đối với thiết kế

[Chẩn đoán hình học](crossed.md) cho thấy biên trung bình có thể giảm ngay cả khi mAP tăng. Ở đây xác định được một phần nguyên nhân theo thứ hạng. Các biểu diễn cho kết quả tốt hơn tập trung mức lấy lại AP vào photo hay đứng cao nhầm lớp. Chưa chứng minh các photo đó có đặc điểm thị giác chung nào có thể nhận ra bằng một ảnh duy nhất. Một cách kiểm chứng tiếp là đối chiếu ảnh cùng lớp, cùng chuẩn và cùng độ phức tạp, xem có thể phân biệt ảnh thường gây nhầm với ảnh đúng khó tìm bằng cấu trúc trong ảnh hay không. Không dùng danh sách ảnh, điểm của truy vấn khác hoặc nhãn để làm giảm điểm khi truy hồi.

Tính lại AP độc lập từ chi phí trên toàn gallery. Chênh lệch AP cực đại theo từng truy vấn của sáu cấu hình dưới $2,3\times10^{-7}$ trên thang 0–1. Giữ nguyên 17.100 photo, gồm cả hàng trùng. Đây là kết quả trên tập phát triển Ext‑1.

[Bảng theo cấu hình](cohort.csv) · [Mười hai hiệu](cohort-changes.csv) · [Mã phân bổ](../../../experiments/ext1_visual_error_audit/cohort.py) · [Mã kiểm tra CPU](../../../experiments/ext1_visual_error_audit/cohort_report.py) · [Cách tái lập](reproduce-direction.md)
