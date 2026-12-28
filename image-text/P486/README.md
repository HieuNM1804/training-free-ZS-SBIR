# P486 · Các hướng logit có đọc được phần value mang tín hiệu?

Trừ tâm theo kênh của 12 hướng logit DD rồi chiếu value lên không gian này như [kế hoạch](plan.md). Tái lập thành phần cosine P485 sai số tối đa 5,22×10⁻⁷. Phần vuông góc đóng góp 0,38946 [0,35636, 0,42375] và 0,33111 [0,29292, 0,37265] đơn vị logit, tương ứng 97,41% và 97,58%. Tỷ trọng cần so với đối chứng cùng số chiều. Không suy ra độc lập thống kê. CI theo lớp neo với đối tác cố định, 10.000 lượt seed 42. Dùng P485, chạy run.py launch, run.py check và report.py. [Bảng](parts.csv).
