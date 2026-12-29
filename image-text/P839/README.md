# P839–844 · Thông tin ngoài tên lớp

[Thiết kế](plan.md) · [Ghép P839](matched.csv) · [Tách họ từ](robust841.csv) · [Cặp P842](matched842.csv) · [Đối chứng P843](sensitivity843.csv) · [Hai nhóm tách rời P844](disjoint844.csv)

Chẩn đoán sau chấm có dùng nhãn trên hai tập phát triển. Các số dưới đây đo liên hệ với AP của từng từ hay AP DD, không tính là gain của hệ retrieval.

P839 ghép được 34/124 và 40/116 trường hợp nên chưa thể ngoại suy từ nhóm ghép. P840–841 xét hai bản vẽ cùng nguồn, đúng một bản có tên trong top 32. Với số từ riêng bằng nhau, loại chuỗi chứa tên và cả thành phần liên thông của tên trên đồ thị 1 láng giềng P437, các từ còn lại của bản có tên hơn trung bình 28,16 / 24,41 điểm AP khi truy hồi từng từ. Không bảo đảm loại hết từ đồng nghĩa.

P842 ghép hai sketch DD cùng lớp, cùng từ đầu và cùng khoảng hạng tên thật. Trong số tên sau hạng 32, có 1.174/4.070 và 1.983/4.807 sketch được ghép, 2.093 và 5.847 cặp. Dùng trung bình AP của từng từ hạng 2–32 ở nửa gallery này để quyết định bên có AP DD cao hơn trên nửa kia. Đảo vai và lấy trung bình. P302 đã lưu AP DD ở chiều ngược, nên phải đọc lại chỉ số đúng. Hai tệp same_side lưu bản cũ để kiểm toán, không dùng cho kết luận. Chênh AP DD có dấu 5,27 / 5,70 điểm. So với chỉ đoán theo hạng tên, lợi thế 2,71 [1,15, 4,20] / 4,50 [1,96, 6,43]. P843 chỉ dùng nhóm 17–32 vẫn cho 4,10 / 4,03, đếm liên kết giữa từ thì −0,06 / −1,23.

P844 dự đoán AP trung bình của các từ 2–16 bằng các từ 17–32 ở nửa photo đối diện. Loại cả họ từ chung giữa hai nhóm trên cả cặp, độ phủ có trọng số 98,8% / 96,3%. Chênh lệch có dấu 4,06 [3,12, 5,15] / 4,42 [2,68, 5,88], hơn dự đoán theo hạng tên thật 3,60 / 3,31. Các từ phụ cùng mang tín hiệu khi chấm bằng nhãn, nhưng điều này chưa chứng minh hai lần khớp độc lập có ích. [P558](../P558/README.md) đã bác bỏ cơ chế đó. Mỗi CI ghép theo lớp 10.000 lần, seed 42. Chạy report.py rồi report840.py tới report844.py trong thư mục này.
