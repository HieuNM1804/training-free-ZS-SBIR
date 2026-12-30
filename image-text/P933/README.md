# P933–936 · Đối chứng cho việc tách nhóm patch

Tách từ block đầu thành hai nhóm xen kẽ, không trao đổi attention và mỗi nhóm có CLS riêng. Kiểm chứng cặp từ sát hạng của nhóm kia sau khi loại tên thật, đo bằng chênh AP một từ P302. P933 vượt thứ tự gốc +7,94 / +6,47 điểm phần trăm. Nhưng P934 thua DD đọc đủ ảnh 19,39 / 14,32 điểm. Loại. P935 giữ CLS chung, so với cắt ngẫu nhiên cùng số cạnh. P936 đo lại mAP trên toàn gallery, bước sang [P937](../P937/README.md).

Bootstrap ghép lớp 10.000 seed 42, chỉ mẫu phát triển. Xem plan, report và dữ liệu NPZ cùng thư mục.
