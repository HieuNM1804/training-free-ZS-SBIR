# Sau khi chạm nét, còn lại bao nhiêu thông tin về ô xuất phát?

[Đăng ký phép đo](escape-plan.md) · [Kết quả](escape.txt) · [Lượt kiểm tra độc lập bằng cùng mã](exit-check.json)

Giữ nguyên tổng attention m trên U của từng head. So sánh vị trí xuất phát thật với vị trí đều trên U, cùng ma trận chuyển. Đây là phép đo độ nhạy của phân bố đích. Không tạo vector thay thế, không tính điểm truy hồi mới. U gồm ô có sai phân nội bộ bằng 0. S là các ô còn lại. Biên nén và nhiễu cũng có thể tạo sai phân.

## Cận hữu hạn cho mọi độ dài đường đi

Đặt $Q=P_{UU}, R=P_{US}, T_i=R_i/\sum_j R_{ij}$ và $H$ là xác suất chạm S đầu tiên. Lượt chạy lại kiểm tra trên mọi hàng của cả 14.179 sketch cho xác suất thoát nhỏ nhất 0,0347399. Mọi đường đi chạm S với xác suất 1. Điều kiện theo vị trí cuối cùng trước khi chạm cho thấy $H_i$ thuộc bao lồi các hàng của T.

Với $N(v)=\|v\|_1/2$, $u$ đều trên U và $\delta=a_U-mu$, cần đo $N(\delta H)$. Chênh lệch có tổng 0 nên cận ban đầu là $N(\delta)\max_{ij} N(T_i-T_j)$. Tách hai phần âm và dương rồi chuẩn hóa từng phần cho hai hỗn hợp trong cùng bao lồi. Khoảng cách giữa chúng bị chặn bởi đường kính của T.

Khởi tạo $b=0,r=\delta$. Cập nhật đồng thời $(b,r)\leftarrow(b+rR,rQ)$. Khi đó $\delta H=b+rH$. Với $c=uT$, $\rho=\max_i N(T_i-c)$ thì

$$ |N(\delta H)-N(b+(\sum_i r_i)c)|\le \rho\|r\|_1. $$

Tổng r có thể khác 0. Giữ số hạng hiệu chỉnh này khi lấy giao các khoảng tại bước 8, 32 với cận ban đầu. Độ rộng trung bình giảm từ 0,0003781 tại bước 8 xuống 0,0000057. Đã kiểm tra 128 ma trận nhỏ bằng nghiệm trực tiếp, gồm trường hợp mọi đích giống nhau, chỉ một đích và xác suất thoát rất nhỏ.

## Kết quả

| Đại lượng | Cận dưới và trên của trung bình | Bao ngoài bootstrap 95% |
|---|---:|---:|
| TV đầu vào, trung bình 12 head | 0,114332 | [0,108619, 0,120330] |
| TV đích, trung bình 12 head | [0,002078, 0,002084] | [0,001823, 0,002376] |
| TV đích, head lớn nhất mỗi sketch | [0,004291, 0,004301] | [0,003776, 0,004895] |
| TV đích, trung bình head, trọng số lỗi A | [0,001844, 0,001849] | [0,001644, 0,002060] |
| Gộp head trước TV, chạm ngay có điều kiện | 0,007116 | [0,006469, 0,007818] |
| Gộp head trước TV, chạm cuối cùng | [0,001870, 0,001876] | [0,001641, 0,002142] |

Cả hai dòng cuối có cùng tổng khối lượng m. Đối chứng trực tiếp chuẩn hóa từng hàng R trước khi tính hỗn hợp. Tỷ số hai trung bình là 26,29–26,36% với bao ngoài [24,42%, 28,18%]. Tính riêng từng head trước khi lấy trung bình, TV đích chỉ bằng 0,696–0,698% khối lượng attention trên ô phẳng. Hai tỷ số có mẫu số khác nhau. Các khoảng bootstrap dùng phân vị 2,5% của cận dưới và 97,5% của cận trên qua 5.000 lần lấy lại 25 lớp có hoàn lại, seed 42.

**Hạ ưu tiên hướng 2.** Đích ít nhạy với vị trí xuất phát. Phải đối chiếu với khởi đầu đều trên U qua cùng H, bên cạnh đối chứng phân đều trực tiếp cho S. Một thay đổi nhỏ của trọng số vẫn có thể tác động lớn sau chiếu value và chuẩn hóa. Chưa có cận cho mAP hay bằng chứng trực tiếp rằng bỏ value ở U có lợi.

Tái lập với cache sketch đã đóng băng trên Kaggle. Chạy lần lượt các mô-đun `experiments.ext1_pair_replay.address`, `experiments.ext1_pair_replay.escape`, `experiments.ext1_pair_replay.check_exit` rồi tải `address.npz`, `escape.npz` và `exit-check.json`. Chạy `python -m experiments.ext1_pair_replay.verify` ở gốc worktree để kiểm lại bản lưu trên CPU.
