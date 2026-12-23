# Từ sketch đến thứ hạng ảnh với z

[Trang tương tác ngoại tuyến](role_zexample.html) · [Minh họa tĩnh](role_zexample.png) · [Kết quả GPU](role_zexample.npz) · [Bộ mô tả gốc](../../../experiments/ext1_pair_replay/refine_descriptor.py)

22/12/2026 · Sketchy Ext-1 phát triển · `research/b1-independent-vocabulary-audit` · nền `4922e206`. Minh họa cấu hình đã khóa. Không chọn lại tham số. Các chỉ số dưới đây tính từ 0, thứ hạng tính từ 1. Trong ba lớp chọn để diễn giải, lấy sketch có AP@all của z gần trung vị lớp nhất trong kết quả đã lưu. Hạng tính trên 17.100 ảnh, giữ cả bản trùng. Chỉ sau khi chấm mới chọn ảnh để hiển thị.

| Sketch | AP@all B1 | AP@all z | Hạng ảnh nguồn theo z | Mục từ đóng góp nhiều nhất cho ảnh hạng 1 của z |
|---|---:|---:|---:|---|
| Cối xay gió 13437 |23,98%|62,90%|4.501|windmill 98,66%|
| Ngựa 4893 |97,42%|98,49%|523|horse 96,62%|
| Cá đuối 6628 |27,25%|11,66%|3.081|plastic bag 98,94%|

Với cối xay gió, “windmill” xếp thứ 2 theo cosine của sketch, thứ 120 theo p và thứ 14 theo z. Nó đứng thứ nhất theo tích tọa độ khi ghép với ảnh hạng 1. Khi thay bằng ảnh nguồn, p của photo trên cùng từ giảm từ 64,968% xuống 0,194%. Ảnh nguồn có vật thể nhỏ giữa bầu trời và cánh đồng. Dữ liệu này không xác định vai trò nhân quả của kích thước vật thể. Tỷ lệ đóng góp là phần của tổng điểm cặp ảnh, không phải hiệu ứng lên AP khi bỏ từ.

## Tái lập

- [Trích xuất trên Kaggle](../../../experiments/ext1_pair_replay/role_zexample.py) dùng cache đã đối chiếu SHA-256 của [lần chạy CLS](../../../experiments/ext1_pair_replay/native_support.py), seed 42. Chạy `python -m experiments.ext1_pair_replay.role_zexample` trong môi trường Ext-1 đã dựng. Điểm và thứ hạng dùng FP32 như lần chấm gốc. Tệp NPZ lưu mã băm, các logit, dữ liệu RGB đầu vào, chỉ số, điểm và hạng. SHA-256 của tệp đã lấy về là `5e4c05ad9eb3412a2094608218fc15e5338e4194b848a092c625d0ae4c7ead20`.
- [Tạo trang](../../../experiments/ext1_pair_replay/role_zexample_page.py) bằng `python -X utf8 -m experiments.ext1_pair_replay.role_zexample_page` ở gốc worktree với [mẫu HTML](../../../experiments/ext1_pair_replay/role_zexample_template.html) và dữ liệu đã lưu. Trình tạo so AP và P@100 của cả hai phương pháp với báo cáo gốc, sai số tuyệt đối dưới 3 × 10⁻⁷. Trang tự chứa dữ liệu, mở được khi không có mạng.
- [Kiểm tra trình duyệt](../../../experiments/ext1_pair_replay/check_zexample.py) bằng `python -X utf8 -m experiments.ext1_pair_replay.check_zexample` với Playwright và Chrome trên Windows. Kiểm tra 12 cặp, tìm kiếm từ, đổi thứ tự và chiều rộng từ 320 đến 1.150 pixel. Tệp PNG chụp trang ở trạng thái tĩnh.
- Ở lượt kiểm tra đầu, phép cộng 33.121 tích bằng FP64 so với tích ma trận FP32 vượt ngưỡng sai số tương đối 10⁻⁵. Chỉ thay dung sai kiểm tra thành 10⁻⁴, giữ nguyên phép xếp hạng FP32. So với điểm GPU, sai số tương đối lớn nhất của tổng tính lại từ logit trên trình duyệt là 4,00 × 10⁻⁵. Đây là lý do các chữ số cuối của tổng có thể khác điểm hiển thị.
