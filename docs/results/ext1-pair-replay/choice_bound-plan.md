# Có thể coi tiên nghiệm tên là xác suất một tên được cân nhắc hay không?

18/12/2026 · research/lexicon-consideration-bound tại e04f01ef40504c31c564b8cfdf6853175ac83488 · T4 · Ext‑1 phát triển, chỉ chẩn đoán. [Mở rộng danh sách](support_split.md) làm hại các lớp đã có tên phù hợp. [Đầu đọc z](refine_measure.md) đặt khối lượng bằng nhau cho O gồm 601 tên công khai và E gồm 32.520 từ bổ sung của tokenizer. Không có gì đảm bảo từ thuộc E có cùng cơ hội được người vẽ cân nhắc như tên vật thể.

## Giả thuyết có thể bác bỏ

Trong [Aoki-Sherwood và cộng sự, AAMAS 2024](https://aamas.csc.liv.ac.uk/Proceedings/aamas2024/pdfs/p2129.pdf), một lựa chọn phải được cân nhắc trước khi được chọn. Lấy xác suất cân nhắc bằng 1 ở O và $c=601/32520$ ở E. Giả thuyết này chỉ bắt nguồn từ tỷ lệ hai trọng số của z. Không chỉnh c. Nếu từng từ được cân nhắc độc lập, xác suất p của bất kỳ tập k từ E không vượt $1-(1-c)^k$. Với p thực đo từ z trước bước chia căn prior, tính

$$H(x)=\max_{k\ge0}\left[\sum_{j=1}^{k}p^\downarrow_{E,j}(x)-1+(1-c)^k\right].$$

Mọi mô hình tuân thủ giả thuyết đó phải đổi ít nhất H khối lượng xác suất theo khoảng cách biến thiên toàn phần. Tính thêm mức buộc phải rời từng tọa độ $U(x)=\sum_{i\in E}(p_i(x)-c)_+$. U vẫn cần thiết nếu bỏ giả thiết độc lập. Cả hai chỉ là cận, không ước lượng ý định người vẽ.

Với $a_i=\min(1,c/p_i)$ ở E và 1 ở O, phần tích phụ thuộc vào lượng vượt mức trên một trong hai ảnh là $F=1-\sum z_{qi}z_{gi}a_{qi}a_{gi}/K$. Đây là phần tích hiện hữu bị tác động, chưa tính lượng phân phối lại. Tách riêng tỷ trọng E trong K, và F bên trong riêng phần E. So photo đúng với hai ảnh sai kẹp cùng mức log K như [phép đo hai tên](event_pair.md). So cả trường hợp ảnh nguồn với 99 nguồn cùng lớp, đó là chẩn đoán phụ. Không đổi thứ hạng.

Chỉ phát triển MVP theo giả thuyết cân nhắc hiếm nếu F trên photo sai cao hơn đúng qua CI ghép, dấu duy trì bên trong phần E. Nếu ngược lại hoặc chưa tách khỏi 0 thì loại. So sánh H, U theo miền, sau đó đối chiếu trên chính ảnh nguồn thay vì so mọi photo với sketch. Kiểm tra độ nhạy khi giới hạn khoảng nội suy bằng trung vị độ rộng tính theo truy vấn. 25 cụm lớp truy vấn, 5.000 lượt bootstrap seed 42, giữ gallery cố định. Không dùng H, F hay nhãn để sửa điểm.
