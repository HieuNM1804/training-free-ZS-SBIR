# Địa chỉ photo bị trùng làm mất bao nhiêu thứ tự cặp?

[Tổn thất khi nén cả hai đầu](TIED_ADDRESS_RESULTS.md) lớn nhất ở photo. Trong 256 địa chỉ khả dụng chỉ có 91 / 56 địa chỉ chứa ảnh. Thay vì buộc mọi ảnh có cùng từ mạnh nhất dùng một thứ hạng, dùng các địa chỉ trống để tách một nhóm tại một thời điểm. Không có nhãn, không lấy thống kê trên sketch, không thay đổi cách chọn địa chỉ sketch.

## Bài toán cho từng lần tách

Với cột w của M, xét tiện ích có trọng số trên mỗi cặp photo. Tiện ích là chênh lệch tuyệt đối nếu thứ hạng đồng chiều với cột gốc, âm của đại lượng đó nếu ngược chiều, 0 khi hòa. Dùng trung bình cột trong mỗi nhóm làm điểm tối ưu hóa tổng tiện ích trên các cặp liên nhóm vì tổng hiệu điểm giữa hai nhóm bằng tích hai kích thước nhân hiệu hai trung bình.

Khi tách A thành L và R, các cặp nối hai nhánh trước đó hòa. Số tiện ích thu hồi trên chúng là

$$|L|\,|R|\,|\mu_{Lw}-\mu_{Rw}|=|A|\left|\sum_{i\in L}(M_{iw}-\mu_{Aw})\right|.$$

Giá trị lớn nhất trên mọi phân hoạch nhị phân bằng $|A|\sum_{i\in A}(M_{iw}-\mu_{Aw})_+$, đạt được bằng cách tách ở trung bình cột. Thay trung bình hai nhóm con khi so với một nhóm ngoài không làm giảm tổng tiện ích vì bất đẳng thức tam giác. Do đó tối đa hóa đại lượng trên qua mọi nhóm và cột cho bước tách tối ưu phần thu hồi bên trong với một truy vấn từ, đồng thời cho cận dưới lên lợi ích toàn cục của cột đó. Không suy ra tối ưu mọi cột, cả chuỗi tách hay AP.

Bắt đầu từ nhóm có cùng từ mạnh nhất, lặp đến 256 mã. Đối chứng cùng ngân sách và cùng bảng điểm trung bình nhóm gồm tách đôi nhóm lớn nhất theo trung vị điểm từ đứng đầu, tách ở trung bình trên cột thắng và chọn theo cùng tiện ích, tách ở trung bình theo cột và nhóm có giảm sai số bình phương lớn nhất, và cùng quỹ đạo chia nhưng tráo ngẫu nhiên ID con trong nhóm cha ban đầu. Đo số cặp còn hòa, tiện ích trên đủ 256 từ, tỷ lệ nhóm thuần theo lớp chỉ ở đánh giá, so mAP với một ID sketch không nén photo, nén thô và FP. Dùng 5 thứ tự phá hòa như trước, đối chiếu phân rã trên một mẫu nhỏ bằng vét cạn. Không chấm TU-Berlin. Nếu không có ưu thế đặc thù so với các cách chia đơn giản, không quy công cho quy tắc theo cặp.

[Hashing as Tie-Aware Learning to Rank](https://openaccess.thecvf.com/content_cvpr_2018/papers/He_Hashing_as_Tie-Aware_CVPR_2018_paper.pdf) đã nghiên cứu hòa hạng. Các ý tưởng phân hoạch và tối đa hóa diện tích ROC đã có ở [các phương pháp xếp hạng bằng cây](https://proceedings.mlr.press/v32/clemencon14.pdf). Thí nghiệm này đo khả năng phục hồi thứ tự 256 cột cố định chỉ nhờ photo, chưa khẳng định tính mới.
