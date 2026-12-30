# P1077 · Đóng góp của tên khi các cách đọc cùng thất bại

Hậu kiểm P1027, P1028, P1052, P1054 và V114 với thứ tự và nhãn khớp. Không chạy suy luận mới. Trong nhóm có tên lớp sau hạng 32, gọi một sketch là khó nếu cả 10 cách đọc ảnh và 25 cách đọc qua từ đều dưới 50 AP. Nhóm này có 1.882 / 1.382 sketch và chiếm 48,16% / 41,30% tổng phần mất của P376. Trừ hạng tử tên đúng sau chấm làm mất 3,77 / 0,52 AP trong nhóm, so với 14,93 / 7,39 ở phần còn lại có tên sau 32.

Ghép không hoàn lại theo lớp và AP P376 chênh tối đa 2 điểm, lần lượt còn 331 cặp trên 22 lớp và 497 cặp trên 18 lớp. Chênh đóng góp tên giữa nhóm khó và đối chứng là −0,58 [−0,99, −0,20] / −0,41 [−1,00, 0,20]. Bootstrap theo lớp 10.000 lần, seed 42. Khoảng ghép 1 và 5 điểm cho kết luận về độ bất định khác nhau. Chọn nhóm theo AP giới hạn diễn giải nhân quả.

Chạy `python audit.py --v114 <thư_mục_V114/full1>` như P1063. [Theo hạng](results.csv) và [ghép độ khó](matches.csv).
