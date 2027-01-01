# Cận đầu tiên gần như chưa loại được từ nào

[Giao thức](WORD_WITNESS_PROTOCOL.md) · [Mã](patchstudy/witness_bounds.py) · [Ext-1](patchstudy/witness_bounds_1.json) · [Ext-2](patchstudy/witness_bounds_2.json)

Kiểm tra trên A100 bằng float64 sau softmax gốc, phá hòa theo chỉ mục nội bộ. Cận dưới từ chính nhóm 200 ảnh mạnh nhất cho từ thứ 64 trên toàn gallery là 0,00004763 và −0,00188704. Cận trên bằng trung bình của 200 giá trị cao nhất của một từ khi bỏ mọi đối thủ còn để lại 32.116 và 32.875 từ phải kiểm tra. Cả bốn nửa nguồn đều để lại 32.875 từ. Số từ tự thắng 64 / 42 và 41, 38 / 26, 28 khớp với [lần trước](SELF_NAMING_RESULTS.md).

Phép đo này không dùng nhãn hay tối ưu theo AP. Kết luận tính toán là cần cải thiện trước cận dưới bằng nhóm ảnh phản ứng với đối thủ mạnh rồi mới loại những từ có cận trên yếu. Không cắt danh sách ứng viên bằng hằng số. Chạy witness_bounds.py như [cách chuẩn bị trước](LEXICAL_TRANSFER_RESULTS.md).
