# Ảnh nào vượt nguồn khi dùng attention riêng?

Sau route_race, Ext‑1. Chia theo nguồn bằng halves. Với mỗi truy vấn ở A, dùng sketch của các nguồn ở B cùng lớp, trọng số đều theo nguồn. Đo cho mỗi photo trong lớp mức thường xuyên đứng trước ảnh nguồn của những sketch này ở mm, rồi đo cùng đại lượng ở aa. Không để ảnh nguồn tự đọ với chính nó. Đảo chiều A/B. Hai bảng này chỉ dùng để tính thống kê sau khi chấm. Không sửa thứ hạng.

Đặt d là chỉ báo photo đứng trước nguồn ở aa trừ cùng chỉ báo ở mm. Tách tổng d của từng truy vấn theo 10% photo đứng trước nguồn thường nhất ở mm trên nửa kia (mốc tham khảo cohort), cùng phép đo cho nhóm tăng tần suất mạnh nhất và nhóm đứng trước thường nhất ở aa. Phân bổ đồng hạng tại ranh giới theo tỷ lệ để giữ đúng 10%. Kiểm tra bảng tổng so với route_race. Quan sát thêm trên các đối thủ không phải nguồn của bất kỳ sketch nào để loại trùng nguồn với nửa ước lượng. Tính cả phần mất mới và phần phục hồi riêng biệt.

Chỉ gọi tăng tập trung vào photo vốn phổ biến nếu nhóm theo mm có cận dưới 95% dương cho phần tăng ròng vượt 10% tổng tăng, trên cả toàn lớp và nhóm ngoài nguồn. Kiểm tra tương tự với nhóm có tần suất tăng mạnh để phân biệt phổ biến sẵn với mới được ưu tiên. Bootstrap ghép cặp 25 lớp 5.000 lần seed 42, không dùng các nhóm làm phương pháp. Đại lượng ở đây là số đối thủ, không phải điểm mAP.
