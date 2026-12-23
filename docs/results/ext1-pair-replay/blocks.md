# Tách liên hệ với trục toàn ảnh trong từng miền

[Thiết kế 1](photo_axis-plan.md) · [Thiết kế 2](blockprobe-plan.md) · [Thiết kế 3](paired_blocks-plan.md) · [Mã đối chứng chéo](../../../experiments/ext1_pair_replay/paired_blocks.py) · [Điểm từng truy vấn](paired_blocks.npz)

Sketchy Ext‑1, 14.179 sketch, 17.100 photo nguyên thứ tự. Nhánh `research/sketch-principal-transport`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Kaggle T4. Cả ba là phân tích sau [MVP đã loại](turn-result.md). Cùng thông điệp fixed-prefix và phép căn có dấu theo [Lin et al.](turn-plan.md). Dữ liệu này đã dùng cho phát triển.

Với ma trận X là moment bậc hai của 49 thông điệp sau căn có dấu từng phần tử và chuẩn hóa Frobenius, p là hướng tổng thông điệp sau căn có dấu và chuẩn hóa. Đặt P = ppᵀ, c = pᵀXp, u = Xp − cp và T = (I−P)X(I−P). Ta có

$$ X = cP + T + pu^T + up^T, \qquad D = cP + T. $$

Mỗi ô chấm bằng tích Frobenius. D giữ nguyên hai khối trên đường chéo, bỏ liên hệ giữa trục toàn ảnh và các hướng trực giao. Chuẩn của D có thể nhỏ hơn 1. Các khoảng dưới đây là bootstrap ghép cặp 5.000 lần theo 25 lớp, seed 42, trọng số theo số truy vấn, không hiệu chỉnh đa kiểm định.

## Vì sao nén photo thành một hướng có thể tốt hơn?

[Đối chứng giữ đáp ứng](photo_axis.txt) giữ X của sketch cố định. B = (Xp)(Xp)ᵀ/c có Bp = Xp. Đổi photo từ B sang X giúp **+2,269** [0,832, 3,768]. Đổi từ B chuẩn hóa sang P giúp **+3,039** [1,747, 4,401]. Cách giải thích rằng mọi hướng phụ của photo đều gây hại không phù hợp dữ liệu.

[Phân rã trên photo](blockprobe.txt) theo một đường đi cố định. Các hiệu AP cộng lại đúng bằng X trừ P. Kết quả phụ thuộc thứ tự thay thế vì AP phi tuyến.

| Thay đổi phía photo | mAP sau bước | ΔmAP ghép cặp và khoảng 95% |
|---|---:|---:|
| P |71,183| Mốc đối chứng |
| P → cP |69,112|−2,071 [−3,033, −1,129]|
| cP → D |70,806|+1,694 [0,412, 3,115]|
| D → X |69,549|−1,257 [−2,058, −0,455]|

Chuẩn hóa lại D đạt 70,937, hơn X 1,389 [0,534, 2,188]. D chuẩn hóa trừ P bằng −0,246 [−0,826, 0,402]. Chưa có bằng chứng D tốt hơn P. Nhân sketch với một số dương không đổi thứ hạng của truy vấn ấy. Nhân từng photo với c riêng có thể đổi thứ hạng. Đây là một bất đối xứng do vai trò trong phép xếp hạng.

## Cùng một thao tác ở hai miền có tác động giống nhau không?

[Đối chứng chéo](paired_blocks.txt) dùng cùng X làm điểm xuất phát. Ký tự đầu là sketch, ký tự sau là photo. Ba ô XX, XD và XP khớp từng giá trị AP và P@100 với lần chạy độc lập trước đó, sai lệch tối đa bằng 0.

| Biểu diễn sketch | Photo X | Photo D | Photo P |
|---|---:|---:|---:|
| X |69,549|70,806|71,183|
| D |69,604|70,657|70,863|

- Tách chỉ ở photo tăng **1,257** [0,455, 2,058], dương ở 19/25 lớp. Khi sketch đã tách, hiệu còn **1,053** [0,148, 1,978].
- Tách chỉ ở sketch tăng 0,055 [−0,556, 0,670]. Khi photo chỉ còn P, hiệu là −0,321 [−1,119, 0,493].
- Hiệu hai can thiệp từ cùng mốc là **+1,202** [0,170, 2,214] nghiêng về photo. Đạt điều kiện bất đối xứng đã định trước. Chưa đủ bằng chứng rằng tác động trái dấu. Tương tác DD − DX − XD + XX là −0,204 [−0,441, 0,005].
- P@100 có hành vi khác. DX so với XX tăng 0,902 [0,290, 1,577] trong khi XD so với XX tăng 0,440 [−0,143, 1,019]. Không đổi chỉ số chính sau khi xem kết quả.

Thí nghiệm định vị một yếu tố làm giảm AP khi dùng moment cho cả hai miền. Chưa tách được ảnh hưởng của miền khỏi vai trò query và gallery. Chưa có cơ sở quy u cho nền, texture hoặc một head cụ thể. Cả sáu ô đều dưới ngưỡng 71,39. Không chọn lại cấu hình, không ghép điểm. Chạy `python -X utf8 -m experiments.ext1_pair_replay.verify` ở gốc worktree để kiểm tra các bảng từ dữ liệu đã lưu.

## Vai trò ứng viên có giải thích được chênh lệch?

[Thiết kế trước phép đảo chiều](role-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role.py) · [Số liệu](role.txt) · [Dữ liệu](role.npz). Cùng thiết bị và phiên bản với các phép thử trên. Chỉ dùng xếp theo cột cho chẩn đoán. Các giá trị AP và P@100 theo hàng trùng từng truy vấn với đối chứng đã lưu. Để kiểm soát độ dài, dùng D chuẩn hóa khi D nằm ở phía ứng viên. Chuẩn hóa query có tác dụng nhân toàn bộ điểm với cùng hệ số dương nên không cần thực hiện.

Gọi a, b là hiệu khi tách phía photo so với tách phía sketch theo hai chiều xếp hạng. AP lấy trung bình trong từng lớp rồi dùng cùng trọng số theo số sketch cho hai chiều.

| Hiệu | D chuẩn hóa, khoảng 95% | Số lớp dương | D gốc, khoảng 95% |
|---|---:|---:|---:|
| a, truy vấn sketch |+1,334 [0,271, 2,326]|19|+1,202 [0,170, 2,214]|
| b, truy vấn photo |−0,157 [−0,887, 0,490]|12|−0,004 [−0,706, 0,610]|
| (a+b)/2, phần nghiêng về miền photo |+0,588 [−0,128, 1,263]|18|+0,599 [−0,141, 1,281]|
| (a−b)/2, phần nghiêng về phía ứng viên |+0,745 [0,185, 1,252]|21|+0,603 [0,079, 1,084]|

Trọng số đều theo lớp cho phần ứng viên +0,710 [0,143, 1,230]. Phần trung bình gắn với vai trò ứng viên vẫn dương khi giữ chuẩn. Chưa đủ bằng chứng kết luận ưu thế đảo chiều vì khoảng của b chứa 0. Cũng chưa thể bác bỏ khác biệt theo miền. Số lượng mẫu, số bản vẽ lại và độ khó giữa hai chiều chưa đồng nhất. Kết quả không cho phép kết luận photo nhiều nền là nguyên nhân hay dùng thống kê ứng viên để sửa điểm.

## Photo nào lặp lại lỗi ở nhiều lớp truy vấn?

[Thiết kế](hub-plan.md) · [Đối chứng mức khó](hub_control-plan.md) · [Phân rã](hub.txt) · [Phân tầng](hub_control.txt) · [Mã đo](../../../experiments/ext1_pair_replay/hub.py). Tổng chi phí các ảnh sai khớp với 1−AP của từng truy vấn, sai số tối đa 2,26 × 10⁻⁷. Với mỗi lớp truy vấn a và lớp photo sai b, 23 lớp khác xác định nhóm 10% trong b. Điều này chỉ dùng phân tích sau xếp hạng. Khoảng bootstrap giữ cố định các nhóm và gallery.

Khi chuyển XX sang XD chuẩn hóa, 10% có mức giảm lỗi lớn nhất ở 23 lớp kia có **1,198 [0,906, 1,487] điểm giảm chi phí gán cho nhóm** khi mAP tăng 1,389. Xem đính chính cuối báo cáo về chuyển chi phí. Hiệu so với một nửa mức tăng là 0,504 [0,097, 0,923]. Nếu chọn theo mức lỗi gốc, đóng góp là 0,741 [0,585, 0,907], chưa tách khỏi một nửa. Với XX sang XP, nhóm theo mức giảm đóng góp 1,963 trong 1,634 do phần còn lại có hiệu âm, CI chứa 0.

Sau phân tầng theo 10 mức chi phí ban đầu, nhóm theo mức giảm có phần dư so với chọn ngẫu nhiên là 0,606 [0,436, 0,779]. Chi phí gốc của nhóm vẫn cao hơn 0,215 [0,138, 0,293]. Phân tầng giảm nhiễu mà chưa loại hết chênh lệch mức khó. Đồng hạng 28 trên 410.400 vị trí. Dùng năng lượng liên kết 1−||D||² đo trên một ảnh để chọn cho phần dư 0,039 [−0,146, 0,231]. Trừ một nửa phần dư theo 23 lớp được −0,264 [−0,402, −0,131]. Bác bỏ dấu hiệu độ lớn theo tiêu chí đã đặt. Ảnh đúng lớp lên hạng cũng có thể làm giảm chi phí được quy cho ảnh sai. Nhóm trên là công cụ chẩn đoán, tuyệt đối không dùng làm đầu vào truy hồi.

## Hướng cố định có giải thích được nhóm lỗi lặp lại không?

[Thiết kế khóa trước](direction-plan.md) · [Mã đo](../../../experiments/ext1_pair_replay/direction.py) · [Kết quả](direction.txt). Đặt t là hướng sau căn có dấu và chuẩn hóa của thành phần bias LayerNorm đi qua V và phép chiếu tuyến tính. Đóng góp hằng khi cộng các patch với trọng số mỗi head có tổng bằng 1 khớp phép đo với sai số 5,56 × 10⁻¹⁶. Hằng này nằm ở tổng thông điệp trước chuẩn hóa. Không được coi nó là một dịch chuyển hằng trong moment sau căn có dấu.

| Dấu hiệu xếp nhóm 10% trong từng tầng chi phí | Phần dư của mức giảm lỗi XX sang XD chuẩn hóa | Khoảng 95% |
|---|---:|---:|
| Năng lượng 2||u||² |0,039|[−0,146, 0,231]|
| (tᵀp)² |0,120|[0,071, 0,177]|
| 2(tᵀp)(tᵀu) |0,147|[0,082, 0,215]|
| 2uᵀ E[X] p, X từ 23 lớp sketch khác |0,525|[0,287, 0,784]|
| Mức giảm AP mất của 23 lớp khác |0,606|[0,436, 0,779]|

Z theo hướng cố định trừ một nửa tham chiếu cuối là −0,155 [−0,230, −0,085]. **Loại giả thuyết về riêng bias LayerNorm** theo ngưỡng đã khóa. Dùng E[X] cho hiệu tương ứng +0,222 [0,058, 0,402], song chi phí ban đầu của nhóm cao hơn 0,418 [0,074, 0,814]. Kết quả này chỉ là kiểm tra điều gì có thể dự báo lỗi khi biết hình học sketch ngoài hai lớp. Không đưa E[X] vào thuật toán. Chưa có bằng chứng rằng bỏ thành phần hằng sẽ cải thiện mAP, cũng chưa có căn cứ cho MVP mới từ dấu hiệu này.

## Đính chính sau khi giữ cố định thứ tự các photo sai

[Thiết kế](exchange-plan.md) · [Mã](../../../experiments/ext1_pair_replay/exchange.py) · [Phân rã](exchange.txt). **Rút nhận định rằng phần lớn mức tăng AP đến từ nhóm 10% photo.** Con số 1,198 ở trên đo mức giảm chi phí gán cho nhóm. Khi hai ảnh sai đổi chỗ, chi phí của từng ảnh thay đổi ngay cả khi AP giữ nguyên.

Gọi v, w là hai dãy chi phí theo thứ tự các vị trí sai trước và sau thay đổi. G và H là chỉ báo một ảnh thuộc nhóm tại các vị trí ấy. Đẳng thức sau chia đều tương tác giữa thay đổi vị trí và thay đổi chi phí.

$$v^T G-w^T H = (v+w)^T(G-H)/2 + (v-w)^T(G+H)/2.$$

Hạng đầu chỉ chuyển chi phí giữa các ảnh sai. Hạng sau phân bổ thay đổi AP ròng. Tổng hạng đầu trên toàn gallery bằng 0. Phép đo tái lập chi phí từng lớp và photo với sai số tối đa 8,68 × 10⁻¹⁹.

| Thay đổi | Nhóm 10% theo 23 lớp khác | Giảm chi phí nhóm | Chuyển giữa các ảnh sai | Phần AP ròng phân bổ | Dư so với 10% tổng ΔAP, CI 95% |
|---|---|---:|---:|---:|---:|
| XX → XD đơn vị | Gốc |1,198|0,974|0,224|0,085 [0,023, 0,145]|
| XX → XD đơn vị | Phân tầng mức khó |0,744|0,615|0,129|−0,009 [−0,033, 0,009]|
| XX → XP | Gốc |1,963|1,665|0,298|0,134 [0,076, 0,199]|
| XX → XP | Phân tầng mức khó |1,208|1,042|0,166|0,002 [−0,019, 0,024]|

Với XD đơn vị, phần AP ròng phân bổ trừ một nửa tổng tăng là −0,470 [−0,758, −0,174] trước phân tầng. Đây là phản chứng cho cách giải thích theo nhóm ảnh gây lỗi lặp lại bằng chỉ số chi phí. Cách phân bổ đối xứng này cũng không xác định tác động nhân quả khi can thiệp riêng từng photo. Không chuyển hướng này thành MVP.


## Can thiệp trực tiếp vào ba nhóm ảnh

[Thiết kế khóa trước](counterfactual-plan.md) · [Mã chẩn đoán](../../../experiments/ext1_pair_replay/counterfactual.py) · [Điểm](counterfactual.npz) · [Bootstrap](counterfactual.txt). Giữ X của sketch. Mỗi photo dùng X hoặc D chuẩn hóa. H là khoảng 10% ảnh sai do 23 lớp kia chỉ ra, R là phần ảnh sai còn lại, C là toàn bộ ảnh đúng lớp. Thay biểu diễn của mọi tổ hợp nhóm và lấy trung bình hiệu riêng theo sáu thứ tự thay thế. Hai đầu khớp từng AP của [phép đo gốc](hub.txt) với sai số tối đa 1,85 × 10⁻¹⁵. **Chỉ chẩn đoán có nhãn. Không được lấy bất kỳ ô trung gian nào làm điểm SBIR.**

| Thay đổi | ΔmAP ghép cặp | Khoảng 95% |
|---|---:|---:|
| Chỉ H, có phân tầng |+0,307|[0,129, 0,471]|
| Chỉ R, có phân tầng |+1,185|[0,325, 2,065]|
| Cả H và R, giữ C |+1,639|[0,582, 2,724]|
| Chỉ C |−0,593|[−1,967, 0,732]|
| Thay C cuối |−0,250|[−1,539, 0,980]|
| Thay tất cả |+1,389|[0,534, 2,188]|

Phân bổ Shapley cho H là 0,867 [0,512, 1,245] trước phân tầng và 0,415 [0,213, 0,615] sau phân tầng. Trừ nửa mức tăng tổng, hiệu lần lượt là 0,173 [−0,349, 0,708] và −0,279 [−0,705, 0,135]. Cả hai đều không qua ngưỡng. H hữu ích nhưng chưa chứng minh chi phối. Thay đổi trên ảnh sai vẫn có tác dụng khi đã thay C, đạt +1,982 [0,790, 3,186]. Không đủ bằng chứng rằng thay đổi trên C gây hại.

Phép phân rã vị trí vừa nêu trả lời câu hỏi khác với can thiệp trực tiếp. Can thiệp thay biểu diễn ảnh sai có thể làm điểm giảm chung so với ảnh đúng do khác thang điểm, dù cùng chuẩn. Kết quả này chưa xác định cơ chế nền hay hình dạng. Không áp dụng quy tắc chọn bằng nhãn, không dùng thống kê 23 lớp khi truy hồi. Chưa có ứng viên đạt điều kiện cho MVP tiếp theo.
