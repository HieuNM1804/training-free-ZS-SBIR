# Tái lập kiểm tra cấu trúc nét

[Giao thức](INK_ORDER_PROTOCOL.md) · [Kiểm tra AP hậu nghiệm](INK_ORDER_CHECK.md) · [Báo cáo](INK_ORDER_RESULTS.md)

Nhánh `research/sketch-patch-ink-order`, xuất phát từ `ff010381`. Mã hóa và chấm trên một Tesla T4 của Google Colab qua `training-free.ipynb`. Giữ dữ liệu và mảng tạm trên runtime. Các tệp JSON trong Git chứa kết quả tổng hợp và hàm băm. [Bản ghi kiểm chứng](patchstudy/ink_manifest.json) dùng SHA-256 của JSON đúng như lúc xuất từ Python, trước khi định dạng thụt dòng để đọc trên Git.

## Tái lập từ RGB

Trên chính nhánh này, chạy [các bước dựng FP, chia gallery và tạo thứ hạng](CORETRIEVAL_REPLAY.md) trong một thư mục trống. Sau đó giữ nguyên thư mục kết quả, biến môi trường, log và biến shell `code`. Bước tiếp theo cần thêm khoảng 7 GiB đĩa tạm, chủ yếu cho 2 × 49 vector và chỉ số 200 photo mỗi vector. Có thể thực hiện tuần tự để hạn chế cạnh tranh RAM và đọc đĩa.

~~~bash
set -eu
python -Bu "$code/ink_test.py"
for job in ink_encode ink_scores ink_measure ink_verify ink_check ink_transfer ink_classes
do
    python -Bu "$code/${job}.py" > "${job}.log"
done
~~~

Không dùng Python với cờ tắt assert. Khi tái lập, kiểm tra các tệp kết quả vừa sinh. Lệnh kiểm toán cuối trang sử dụng bản lưu trong Git. Công thức ở [ce_moments.py](patchstudy/ce_moments.py) xếp ổn định theo chỉ số gốc khi điểm bằng nhau. Tính trung bình precision tại các hạng có hit trong phạm vi chấm, bằng 0 nếu không có hit. Ext-1 chấm toàn bộ 17.100 photo, Ext-2 chấm 200 hạng đầu trong 12.552 photo. So với evaluator bằng điểm đơn điệu bảo toàn thứ tự. Danh sách để đo lặp dùng thứ tự phá hòa theo seed 42 từ [cr_propose.py](patchstudy/cr_propose.py) như ở phép đo trước.

| Công việc | Commit | Kết quả Ext-1 | Kết quả Ext-2 |
|---|---|---|---|
| [Mã hóa cùng sketch dưới hai can thiệp](patchstudy/ink_encode.py) | `d04335c8` | [JSON](patchstudy/ink_encode_1.json) | [JSON](patchstudy/ink_encode_2.json) |
| [Ghi điểm, vị trí chọn và thứ hạng trước đánh giá](patchstudy/ink_scores.py) | `a5078d3f` | [JSON](patchstudy/ink_scores_1.json) | [JSON](patchstudy/ink_scores_2.json) |
| [Đo AUC và ảnh hưởng của biến đổi](patchstudy/ink_measure.py) | `84c6dda2` | [JSON](patchstudy/ink_measure_1.json) | [JSON](patchstudy/ink_measure_2.json) |
| [Tái tính độc lập bằng NumPy và mã hóa đơn](patchstudy/ink_verify.py) | `ff40dd7d` | [JSON](patchstudy/ink_verify_1.json) | [JSON](patchstudy/ink_verify_2.json) |
| [Đối chiếu 49 AP và các vị trí đã chốt](patchstudy/ink_check.py) | `b2acb74f` | [JSON](patchstudy/ink_check_1.json) | [JSON](patchstudy/ink_check_2.json) |
| [Chuyển lựa chọn có nhãn sang nửa gallery khác](patchstudy/ink_transfer.py) | `4b3c2938` | [JSON](patchstudy/ink_transfer_1.json) | [JSON](patchstudy/ink_transfer_2.json) |
| [Phân rã theo lớp trên cùng lựa chọn](patchstudy/ink_classes.py) | `698330dc` | [JSON](patchstudy/ink_classes_1.json) | [JSON](patchstudy/ink_classes_2.json) |

Giao thức ban đầu ở `642dd5f6`. Thử nghiệm nhỏ ở `ec100d51`. Kế hoạch kiểm tra AP ở `5ab02bb8` sau khi đọc AUC Ext-1. Bản đầu của bước này ở `da4dae57` dừng trước khi tính AP do tên hàm labels bị che khi import. Phiên bản chạy dùng tên riêng cho hàm đọc các lớp lặp, đổi tên đầu ra thành ink_check. Các điểm, lựa chọn, biến đổi và mẫu giữ nguyên. Bản lỗi chỉ lưu trong lịch sử Git.

Kế hoạch kiểm tra chuyển nửa ở [adfa1bd1](INK_ORDER_TRANSFER.md), phân rã mô tả ở [bfd667f1](INK_ORDER_CLASSES.md). Mỗi lượt có [bản ghi chuyển nửa](patchstudy/ink_transfer_manifest.json) và [bản ghi phân rã](patchstudy/ink_classes_manifest.json) riêng. Các bước bổ sung này đều dùng đầu ra đã chốt của lượt chính và dùng nhãn để chẩn đoán.

## Cách đọc

- Trong `ink_measure`, các khóa `all` và `miss` dùng toàn split và nhóm trượt cả hai danh sách QG. Hai khóa `a`, `b` dùng nửa tương ứng để xác định nhóm. Sự lặp luôn đo trên cùng hai nửa. Phần `effect` dùng top 200 toàn gallery cho từng ảnh gốc và biến đổi. Mỗi sketch đóng góp một tỷ lệ trong các vị trí có nét. Tên lớp sai thường gặp được lấy từ [nhóm đã xác định](CORETRIEVAL_RESULTS.md) trước can thiệp.
- `positive` và `negative` đếm sketch có ít nhất một patch tương ứng. `auc` so mọi cặp, `near` dùng cặp gần lượng mực nhất, `hit` đánh giá lựa chọn đầu tiên trên mọi sketch của nhóm. `own` so AUC khi tính lại nhãn trên các vector trộn, giới hạn vào giao các sketch đủ điều kiện. `own_hit` so tỷ lệ trúng với nhãn được tính riêng, trên mọi sketch. Các khoảng ghi lần lượt ước lượng, cận dưới và cận trên 95%. `pixel_minus` trừ từng mốc theo thứ tự trong `methods`. Hàng uniform là kỳ vọng chính xác của chọn đều trong ô có nét. Với AUC dùng 50 cho điểm đồng hạng.
- Trong `ink_check`, `full` dùng toàn nhóm, `with_repeat` yêu cầu ít nhất một ô có nét lặp lớp đúng, `no_repeat` là phần còn lại, `improving` yêu cầu AP của ít nhất một trong 49 patch lớn hơn AP của FP. `improve_no_repeat` áp dụng đồng thời hai điều kiện. `retained_ink` và `retained_repeat` đếm số sketch còn ít nhất một patch đạt đúng AP lớn nhất sau từng phép lọc. `top3` chỉ đo trên `improving`, tính cả trường hợp đồng hạng với hạng ba. `diff` trừ từng mốc còn lại khỏi vị trí được chọn theo độ nhạy của token.
- Trong `ink_transfer`, `ab` chọn ở A chấm B, `ba` đổi chiều. `primary` giữ mọi ảnh đích, `distinct` bỏ các ảnh trùng đúng vector với nguồn ở đích. `all`, `source`, `fixed` lần lượt là toàn split, nhóm trượt hai danh sách ở nguồn, nhóm trượt hai danh sách trên toàn gallery. `old` đối chiếu trần cho phép giữ FP với lần chuyển nửa của [nghiên cứu trước](RIVAL_RESULTS.md). `gap` đo AP chênh trên đích khi chọn theo AP nguồn giữa toàn bộ 49 ô và các ô có nét. `subset_gap` chỉ xét sketch mà một ô trắng thắng nghiêm ngặt trên nguồn. `overlap` đếm số sketch có ô trắng tốt hơn tất cả ô có nét ở cả hai nửa, không bắt buộc cùng một vị trí.
- Trong `ink_classes`, `wtl` đếm thắng / hòa / thua ở đích trong các trường hợp nguồn chọn ô trắng. `both`, `only_white`, `only_drawn`, `neither` cho biết hai ô, riêng trắng, riêng có nét hay không ô nào tìm được ít nhất một ảnh đúng ở top 100 đích. Ba số trong mỗi danh sách lần lượt là số sketch, tổng hiệu AP và tổng hiệu số ảnh đúng trong 100 kết quả. P@100 tính theo điểm phần trăm nên hiệu bằng hiệu số ảnh. `except_common` chỉ là phân tích mô tả loại một lớp thường gặp, không dùng để báo điểm benchmark.
- Độ chính xác theo lớp và AP trên các sketch cùng được dùng để phân tích khả năng giữ patch tốt. Chúng dùng lại gallery và nhãn nên các tỷ lệ giữ được có tính mô tả. Không được dùng chúng để chọn tại thời điểm truy vấn.

## Kiểm chứng tại chỗ

Chạy các lệnh từ thư mục `patch-research` trên bản Git bằng Python chuẩn. Hai lệnh kiểm tra đầu vào, kết quả đã lưu và điều kiện dừng. Không yêu cầu ảnh, CLIP hay GPU.

~~~bash
python -Bu patchstudy/cr_audit.py
python -Bu patchstudy/ink_audit.py
~~~
