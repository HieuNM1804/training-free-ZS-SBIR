# Một từ có quyết định ích lợi của ô thắng?

Sau [tách từ](PATCH_VOCABULARY_HALVES_RESULTS.md), giữ nguyên ô thắng trên A. Với từng từ trong top 32 của ô, tính AP ở A khi bỏ riêng tích của từ đó. Chọn từ làm giảm AP nhiều nhất. Chấm trên B rồi đảo vai. Tắt cùng ID phía sketch ở cả ô thắng và Q. Photo không đổi.

So với từ đầu, từ liền hạng, [tên lớp đúng](NAME_REMOVAL_RESULTS.md) và chỉ dùng từ được chọn. Tách hạng gốc, ca thiếu tên và nhóm cả hai dưới 50. Nếu bỏ từ làm mất hơn nửa lợi thế so Q trên cả hai split thì ưu tiên nhận ra từng từ, nếu không thì kiểm tra nhóm từ. [Chỉ hậu kiểm](GOAL.md).
