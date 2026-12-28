# P289 · Kiểm soát mã lớp và phân rã lợi ích trên sketch

Chẩn đoán sau chấm. Với seed 42, nếu đổi trọng số sang một cột rỗng dùng chung theo nhãn ở hai phía, mAP đạt 86,723/90,633. Bỏ cột chung ở cả hai phía còn 75,690/74,250. Một phần lợi ích khi dùng nhãn ở cả hai phía có thể do mã lớp chung. Đối chứng quan trọng hơn là chỉ sửa sketch và giữ nguyên photo.

Trung bình 5 seed của P288, các sketch có tên đúng ngoài hạng 512 chiếm 1.929 và 2.369 truy vấn, đóng góp +7,905/+11,644 điểm trên toàn tập. Tên chính xác không bao hàm mọi từ đồng nghĩa. Xem `controls.csv` và `buckets.csv`.
