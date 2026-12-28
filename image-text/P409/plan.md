# P409 · Hướng đáp ứng MLP ngay trước khi đọc 49 patch

P408. Chỉ tác động patch block 11, giữ nguyên CLS. Viết cập nhật phụ thuộc attention là d=a+m(x+a)−m(x). Thử chính chiếu d lên a rồi khôi phục chuẩn d từng patch. Đối chứng chiếu không giữ chuẩn, bỏ phần dọc giữ phần trực giao, chỉ giảm chuẩn d đến chuẩn phần dọc. Kiểm tra sai số và DD. Chỉ giữ khi tăng ≥1,5 mAP cả hai mẫu P350 với CI dương, tăng ròng top 32 và cứu tên ngoài 512. Bootstrap cặp theo lớp 10.000 lượt seed 42. Không chọn layer bằng điểm. Một sketch, β=90, dot photo DD.
