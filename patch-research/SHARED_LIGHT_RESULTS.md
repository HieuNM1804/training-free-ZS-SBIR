# Giữ hướng sáng chung trên các miền không cải thiện so với xoay riêng từng miền

[Thiết kế 8ac671e2](SHARED_LIGHT_PROTOCOL.md) · [Tạo bề mặt 2121b7f9](patchstudy/shared_light_encode.py) · [Đánh giá d5bf0bd9](patchstudy/shared_light_grade.py) · Mã hóa [1](patchstudy/shared_light_encode_1.json), [2](patchstudy/shared_light_encode_2.json) · Xếp hạng [1](patchstudy/shared_light_grade_1.json), [2](patchstudy/shared_light_grade_2.json)

**Dừng giả thuyết ánh sáng chung.** Hiệu so xoay theo vùng là +0,0014 [−0,121, +0,119] / −0,176 [−0,554, +0,113] điểm mAP. So với gốc và tô phẳng −0,53 [−1,33, 0,16] / −0,65 [−1,53, 0,22]. So với đối chứng đơn giản lật cả hai −1,29 [−2,14, −0,56] / −1,45 [−2,41, −0,52]. Dù hơn FP +8,17 [5,71, 10,77] / +12,76 [8,29, 17,46], không có lý do giữ phép tạo bề mặt.

## Thiết kế

Dùng hỗ trợ của [ảnh tô trước](OPEN_DISTANCE_RESULTS.md), giải Poisson rồi lấy căn như [Baran và Lehtinen](https://alecjacobson.com/weblog/media/notes-on-inflating-curves-2009-baran.pdf). Pháp tuyến cho bốn mức xám từ hai cặp hướng ngược nhau, không sửa các nét. Với bản thử, tất cả các miền nhận cùng hướng chiếu. Đối chứng đổi hướng theo miền hoặc từng pixel chỉ hoán vị vòng bốn mức ở mỗi pixel. Ba cấu hình đều giữ chính xác đa tập ở từng pixel. Trung điểm về đúng bản tô phẳng, sai số đo lớn nhất 5,97×10⁻⁸ theo thang 0–1. Dư phương trình lớn nhất 2,82×10⁻¹¹. Không sử dụng ảnh độ sâu hoặc bộ học.

| Cách tính | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|Gốc và tô|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|
|Gốc, tô và lật cả hai|78,619 / 85,054 / 5,600 / 56,687|78,900 / 76,858 / 4,553 / 32,622|
|Bốn hướng chung, bỏ gốc|74,594 / 80,768 / 6,749 / 66,402|75,555 / 73,682 / 5,562 / 40,302|
|Gốc và hướng đổi theo pixel|78,158 / 84,598 / 5,783 / 53,136|78,869 / 76,723 / 4,577 / 31,433|
|Gốc và hướng đổi theo vùng|77,325 / 83,438 / 6,256 / 62,830|77,627 / 75,603 / 4,924 / 34,623|
|Gốc và hướng chung|77,326 / 83,468 / 6,206 / 62,793|77,451 / 75,476 / 4,955 / 34,687|

Ngoài FP, tất cả dùng Q của sketch, B của photo và cùng 32.875 từ. Với chiếu sáng có bản gốc, dành 1/2 khối lượng cho phân bố gốc và 1/2 cho trung bình bốn phân bố của bốn hướng. Đối chứng lật dùng trung bình cộng bốn phân bố của gốc, tô và hai bản lật ngang. Chi phí đề xuất là năm lượt mã hóa sketch. Đối chứng lật dùng bốn. Kết quả lật cao hơn gốc và tô 0,76 / 0,80 điểm trong lần chấm này. Giữ đối chứng này cho thí nghiệm sau, không xem lấy trung bình bốn bản là đóng góp khoa học.

## So sánh có điều kiện

Có 66 / 9 sketch không có pixel được tô và 431 / 322 chỉ có một vùng. Ở nhóm một vùng, xoay trong vùng chỉ thay thứ tự bốn hướng nên AP giữ nguyên, khớp kiểm tra. Trong 13.682 / 12.363 sketch nhiều vùng, tỷ lệ diện tích được gán hướng khác vùng lớn nhất trung bình 29,4% / 29,5%. So sánh chung trừ xoay theo vùng trong nhóm này là +0,00 [−0,13, 0,12] / −0,18 [−0,57, 0,12] điểm. Khi gộp pixel rồi mới tính tỷ lệ lệch hướng trên toàn tập, tỷ lệ là 26,4% / 28,4%. Pixel có pháp tuyến thẳng vẫn có thể nhận cùng giá trị khi thay hướng.

Hậu kiểm nếu biết nhãn để chọn một trong bốn hướng cho từng sketch (đều ghép với gốc) thu được 79,32 / 80,69 với hướng chung và 79,24 / 80,76 với xoay riêng. Chênh +0,08 [−0,06, 0,22] / −0,08 [−0,35, 0,19]. Trần này không chứng minh có cách chọn hướng. [Thứ tự lớp đúng J](EARLY_COVERAGE_RESULTS.md) là 1,905 / 1,761 với hướng chung và 1,810 / 1,694 với đối chứng lật, J nhỏ tốt hơn. Hàng đổi theo từng pixel cao hơn cả hai cách dùng ánh sáng có cấu trúc. Đây là đối chứng hậu kiểm, không thay phương pháp sau khi xem kết quả.

## Tái lập

Trên A100, training-free.ipynb, cache như [thử danh sách FP](FP_ADMISSION_RESULTS.md) và [bản lật](patchstudy/mirror_encode.py). Từ thư mục đầu ra với ab_src trong PYTHONPATH chạy `python -u ../patchstudy/shared_light_encode.py > shared_light_encode.log` rồi `python -u ../patchstudy/shared_light_grade.py`. 10 worker nạp và dựng miền, 8 tiến trình đối chiếu KD-SBIR đủ 8 hàng, giữ ảnh trùng. Đối chiếu AP và P sai số dưới 0,000021 điểm. Dựng lại từ RGB cho 12 cặp mỗi split khi thêm, bớt, lặp, đảo photo và sketch khác, thêm ảnh đứng đầu, sai số tuyệt đối tối đa dưới 6,03×10⁻⁷ cho phương pháp chính. Seed 42 cho hoán vị hướng, phá hòa và 10.000 lượt bootstrap ghép lớp. Không chỉnh TU-Berlin. Hai split đã dùng để phát triển.
