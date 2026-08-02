# Kịch bản thuyết trình — Dự đoán giá xe ô tô cũ tích hợp AI

Tài liệu này là phần ghi chú diễn giải cho bộ PowerPoint `Du_Doan_Gia_Xe_O_To_Cu_Tich_Hop_AI.pptx`. Nội dung được xây dựng từ source code, dataset, báo cáo Word, model và năm ảnh giao diện hiện có của dự án.

## Hướng dẫn trình bày chung

- Thời lượng đề xuất: khoảng 12–15 phút, chưa bao gồm phần hỏi đáp.
- Không đọc nguyên văn nội dung trên slide. Slide chỉ cung cấp từ khóa; người trình bày dùng phần “Lời thuyết trình gợi ý” để diễn giải.
- Khi nói về R², dùng cụm từ “hệ số xác định trên tập kiểm thử”, không gọi R² là “độ chính xác tuyệt đối”.
- Khi nói về giá dự đoán và độ tin cậy, luôn nhấn mạnh đây là thông tin tham khảo, không phải cam kết về giá giao dịch thực tế.
- Không khẳng định CNN xử lý hình ảnh trong dự án. CNN 1D ở đây xử lý chuỗi sáu trạng thái vòng đời được tạo từ dữ liệu dạng bảng.
- Random Forest trong thư mục con `valudrive/` là phiên bản cũ; website hiện hành ở thư mục gốc sử dụng CNN 1D kết hợp LSTM.

---

## Slide 1 — Trang bìa

**Mục tiêu:** Mở đầu ngắn gọn, giới thiệu đề tài, đơn vị thực hiện và định hướng chính của sản phẩm.

**Thời lượng gợi ý:** 25–35 giây.

**Nội dung trọng tâm:**

- Tên đề tài: Dự đoán giá xe ô tô cũ tích hợp AI.
- Trường Đại học Phan Thiết, Khoa Công nghệ Thông tin.
- Đề tài môn Lập trình Python, thực hiện năm 2026.
- Tên sản phẩm: ValuDrive AI.

**Lời thuyết trình gợi ý:**

“Kính chào thầy/cô và các bạn. Nhóm chúng em xin trình bày đề tài **Dự đoán giá xe ô tô cũ tích hợp AI**, được thực hiện trong môn Lập trình Python tại Khoa Công nghệ Thông tin, Trường Đại học Phan Thiết. Sản phẩm của đề tài có tên là **ValuDrive AI**. Hệ thống sử dụng dữ liệu xe đã qua sử dụng kết hợp mô hình học sâu để đưa ra mức giá tham khảo, khoảng giá, tỷ lệ khấu hao và độ tin cậy, sau đó hiển thị kết quả trên một website trực quan.”

**Câu chuyển ý:** “Trước khi đi vào nội dung kỹ thuật, nhóm xin giới thiệu các thành viên thực hiện đề tài.”

---

## Slide 2 — Thành viên nhóm

**Mục tiêu:** Giới thiệu đầy đủ thành viên, không tự bổ sung vai trò nếu chưa có tài liệu phân công chính thức.

**Thời lượng gợi ý:** 20–25 giây.

**Nội dung trọng tâm:**

- Nguyễn Duy Khang — K15THO0013.
- Huỳnh Hoài Mong — K15THO0016.
- Phạm Văn Quỳnh — K15THO0024.

**Lời thuyết trình gợi ý:**

“Nhóm thực hiện đề tài gồm ba thành viên: bạn Nguyễn Duy Khang, mã số sinh viên K15THO0013; bạn Huỳnh Hoài Mong, mã số sinh viên K15THO0016; và bạn Phạm Văn Quỳnh, mã số sinh viên K15THO0024. Trong quá trình thực hiện, nhóm cùng tham gia nghiên cứu dữ liệu, xây dựng mô hình, phát triển website và hoàn thiện phần báo cáo.”

**Câu chuyển ý:** “Tiếp theo là môi trường và các công nghệ thực tế được sử dụng trong source code.”

---

## Slide 3 — Môi trường thực thi và công nghệ

**Mục tiêu:** Chứng minh lựa chọn công nghệ dựa trên source code và `requirements.txt`, không liệt kê công nghệ không xuất hiện trong dự án.

**Thời lượng gợi ý:** 45–55 giây.

**Nội dung trọng tâm:**

- Backend: Python và Django.
- Cơ sở dữ liệu: SQLite thông qua Django ORM.
- Frontend: HTML, CSS, JavaScript, Fetch API và Canvas 2D.
- AI: TensorFlow/Keras, scikit-learn, NumPy và pandas.
- Lưu artifact: định dạng `.keras`, `.pkl` và JSON; sử dụng joblib.
- Source và tài liệu không ghi rõ hệ điều hành hoặc IDE.

**Lời thuyết trình gợi ý:**

“Về công nghệ, phần máy chủ được xây dựng bằng **Python và Django**. Django phụ trách định tuyến, xử lý request, xác thực người dùng, gọi mô hình và làm việc với cơ sở dữ liệu **SQLite**. Phần giao diện sử dụng HTML, CSS và JavaScript; các yêu cầu dự đoán được gửi bất đồng bộ bằng Fetch API. Riêng trang trực quan hóa mô hình dùng Canvas 2D để vẽ heatmap activation.

Đối với AI, dự án dùng TensorFlow/Keras để xây dựng và nạp mô hình CNN 1D kết hợp LSTM. Scikit-learn được dùng cho LabelEncoder, StandardScaler, chia tập dữ liệu và tính các chỉ số đánh giá. NumPy, pandas và joblib hỗ trợ xử lý dữ liệu và lưu các bộ tiền xử lý. Source code không ghi rõ hệ điều hành hoặc IDE, vì vậy nhóm không tự suy đoán hai thông tin này trong bài trình bày.”

**Câu chuyển ý:** “Từ các công nghệ trên, hệ thống được tổ chức theo kiến trúc tổng thể như sau.”

---

## Slide 4 — Sơ đồ tổng thể hệ thống

**Mục tiêu:** Giải thích rõ hai luồng: huấn luyện mô hình ngoại tuyến và suy luận trên website.

**Thời lượng gợi ý:** 55–70 giây.

**Nội dung trọng tâm:**

- Dataset xe cũ → tiền xử lý → đặc trưng → mô hình AI → tỷ lệ giá trị còn lại → giá dự đoán.
- Mô hình được huấn luyện ngoại tuyến và lưu thành artifact.
- Django nạp model, encoder và scaler khi ứng dụng khởi động.
- Website gọi API dự đoán, API so sánh hoặc API activation.
- SQLite lưu tài khoản và lịch sử dự đoán.

**Lời thuyết trình gợi ý:**

“Sơ đồ thể hiện hai giai đoạn chính. Ở giai đoạn thứ nhất, dữ liệu từ `cars_dataset.csv` được kiểm tra, làm sạch, mã hóa và tạo thêm đặc trưng. Mỗi bản ghi sau đó được chuyển thành một tensor chuỗi có kích thước 6 nhân 14 để huấn luyện mô hình CNN 1D kết hợp LSTM. Model không dự đoán trực tiếp số tiền mà dự đoán **tỷ lệ giá trị còn lại**; tỷ lệ này được nhân với giá gốc tham chiếu để tạo ra giá xe dự đoán.

Ở giai đoạn vận hành, Django nạp sẵn model, encoder và scaler. Khi người dùng gửi thông tin xe, backend chỉ thực hiện tiền xử lý và suy luận, không huấn luyện lại. Kết quả được trả về giao diện, đồng thời lịch sử dự đoán được lưu trong SQLite. Tài khoản quản trị còn có thể gọi API activation để quan sát phản ứng bên trong hai nhánh CNN và LSTM.”

**Câu chuyển ý:** “Trong toàn bộ luồng đó, mô hình AI đảm nhận vai trò trung tâm là chuyển đặc trưng xe thành mức giá tham khảo.”

---

## Slide 5 — Vai trò của mô hình AI

**Mục tiêu:** Làm rõ đầu vào, quá trình học và đầu ra của mô hình bằng ngôn ngữ dễ hiểu.

**Thời lượng gợi ý:** 55–65 giây.

**Nội dung trọng tâm:**

- Mười trường do người dùng nhập.
- Giá gốc tham chiếu, tuổi xe và km trung bình mỗi năm được hệ thống bổ sung.
- CNN 1D phát hiện mẫu biến đổi cục bộ giữa các giai đoạn gần nhau.
- LSTM tổng hợp ảnh hưởng theo thứ tự trong toàn bộ vòng đời.
- Đầu ra gồm giá dự đoán, khoảng giá ±5%, khấu hao và độ tin cậy.

**Lời thuyết trình gợi ý:**

“Người dùng cung cấp mười nhóm thông tin chính, gồm hãng xe, dòng xe, năm sản xuất, số kilomet đã đi, nhiên liệu, hộp số, tình trạng, số chủ sở hữu, xuất xứ và màu xe. Backend lấy thêm giá gốc trung vị của đúng hãng và dòng xe trong dataset, đồng thời tính tuổi xe và số kilomet trung bình mỗi năm.

Nhánh CNN 1D tìm các mẫu thay đổi cục bộ giữa những mốc vòng đời gần nhau. Nhánh LSTM đọc sáu mốc theo thứ tự để tổng hợp ảnh hưởng tích lũy. Sau khi kết hợp hai nhánh với trạng thái hiện tại của xe, model trả về tỷ lệ giá trị còn lại. Hệ thống chuyển tỷ lệ đó thành giá tiền và hiển thị thêm khoảng giá ±5%, tỷ lệ khấu hao và một chỉ số độ tin cậy. Các kết quả này hỗ trợ tham khảo, không thay thế việc kiểm tra và định giá xe trong thực tế.”

**Câu chuyển ý:** “Việc xây dựng công cụ này xuất phát từ những khó khăn rất cụ thể của bài toán định giá xe cũ.”

---

## Slide 6 — Lý do chọn đề tài

**Mục tiêu:** Trình bày vấn đề thực tế và giá trị của giải pháp, không đưa số liệu thị trường không có nguồn.

**Thời lượng gợi ý:** 40–50 giây.

**Nội dung trọng tâm:**

- Giá xe cũ phụ thuộc nhiều yếu tố.
- Định giá bằng kinh nghiệm dễ thiếu nhất quán.
- AI có thể học quan hệ phi tuyến từ dữ liệu.
- Website giúp người dùng tiếp cận kết quả nhanh hơn.

**Lời thuyết trình gợi ý:**

“Nhóm lựa chọn đề tài vì định giá xe cũ là một bài toán có nhiều biến số. Hai chiếc xe cùng dòng và cùng năm sản xuất vẫn có thể khác giá đáng kể do kilomet sử dụng, tình trạng, số chủ sở hữu, nhiên liệu hoặc xuất xứ. Nếu chỉ dựa trên kinh nghiệm cá nhân, quá trình đánh giá có thể tốn thời gian và thiếu tính thống nhất.

AI phù hợp với bài toán này vì có khả năng học mối quan hệ phi tuyến giữa nhiều đặc trưng cùng lúc. Khi được tích hợp vào website, kết quả có thể được cung cấp nhanh, nhất quán và dễ tiếp cận hơn cho người mua, người bán hoặc cửa hàng xe cũ.”

**Câu chuyển ý:** “Từ vấn đề đó, nhóm xác định ba mục tiêu chính cho đề tài.”

---

## Slide 7 — Mục tiêu đề tài

**Mục tiêu:** Nêu rõ sản phẩm cần đạt được ở ba lớp: dữ liệu–mô hình, ứng dụng và giá trị người dùng.

**Thời lượng gợi ý:** 40–50 giây.

**Nội dung trọng tâm:**

- Xây dựng pipeline dữ liệu và mô hình AI.
- Tích hợp mô hình vào website Django.
- Cung cấp kết quả định giá và các chức năng hỗ trợ quyết định.

**Lời thuyết trình gợi ý:**

“Mục tiêu thứ nhất là xây dựng một quy trình hoàn chỉnh từ dữ liệu đến mô hình: kiểm tra dữ liệu, mã hóa, tạo đặc trưng, huấn luyện, đánh giá và lưu model. Mục tiêu thứ hai là tích hợp model vào một website Django để người dùng có thể nhập thông tin xe và nhận kết quả ngay trên giao diện.

Mục tiêu cuối cùng là tạo ra giá trị sử dụng thực tế. Ngoài một con số dự đoán, hệ thống còn cung cấp khoảng giá, tỷ lệ khấu hao, độ tin cậy, lịch sử và chức năng so sánh hai xe. Qua đó, người dùng có thêm một nguồn tham khảo trước khi đưa ra quyết định mua hoặc bán.”

**Câu chuyển ý:** “Để hiểu mức độ áp dụng của hệ thống, chúng ta cần nhìn rõ phạm vi và ranh giới của dữ liệu hiện có.”

---

## Slide 8 — Phạm vi và ranh giới dữ liệu

**Mục tiêu:** Trình bày quy mô thật của dataset đồng thời chủ động thừa nhận các giới hạn chất lượng dữ liệu.

**Thời lượng gợi ý:** 55–70 giây.

**Nội dung trọng tâm:**

- 17.096 bản ghi, 52 hãng và 799 dòng xe.
- Năm sản xuất từ 1985 đến 2027.
- Giá bán từ khoảng 41,7 đến 3.424,4 triệu đồng.
- Có 251 bản ghi năm 2027 cần được rà soát.
- Một phần giá được chuẩn hóa hoặc ước lượng theo quy tắc.
- URL nguồn dataset ban đầu không được lưu trong project.

**Lời thuyết trình gợi ý:**

“Dataset hiện hành có 17.096 bản ghi, bao phủ 52 hãng và 799 tên dòng xe. Năm sản xuất trải từ 1985 đến 2027; giá bán trong dữ liệu nằm trong khoảng 41,7 đến hơn 3.424 triệu đồng. Quy mô này giúp mô hình quan sát được nhiều phân khúc giá và nhiều loại xe khác nhau.

Tuy nhiên, nhóm cũng xác định một số ranh giới quan trọng. Dataset có 251 bản ghi mang năm 2027, là dữ liệu tương lai so với thời điểm thực hiện năm 2026 và cần được kiểm tra lại trước khi triển khai thực tế. Script chuẩn bị dữ liệu cho thấy một phần giá đã được chuẩn hóa hoặc ước lượng theo quy tắc. Ngoài ra, project không lưu URL nguồn dataset ban đầu. Vì vậy, các kết quả đánh giá phải được hiểu trong phạm vi của chính dataset hiện tại, chưa phải bằng chứng đầy đủ về hiệu quả trên toàn bộ thị trường.”

**Câu chuyển ý:** “Tiếp theo, nhóm trình bày cấu trúc cụ thể và phân bố của dataset này.”

---

## Slide 9 — Dataset hiện hành

**Mục tiêu:** Giới thiệu cấu trúc 12 cột và giúp người nghe hình dung một bản ghi xe được biểu diễn như thế nào.

**Thời lượng gợi ý:** 50–60 giây.

**Nội dung trọng tâm:**

- Bảy cột phân loại và năm cột số.
- Tệp cuối không có ô trống hoặc bản ghi trùng.
- Toyota, Ford và Chevrolet là các hãng có nhiều bản ghi nhất.
- Ví dụ một bản ghi Ford F-350 năm 2025.

**Lời thuyết trình gợi ý:**

“Tệp dữ liệu cuối có 12 cột. Bảy cột dạng phân loại gồm hãng xe, dòng xe, nhiên liệu, hộp số, tình trạng, xuất xứ và màu xe. Năm cột dạng số gồm năm sản xuất, số kilomet đã đi, số chủ sở hữu, giá gốc và giá bán. Qua kiểm tra trực tiếp tệp hiện hành, dataset không còn giá trị trống và không có bản ghi trùng hoàn toàn.

Biểu đồ bên trái cho thấy Toyota và Ford là hai hãng có số bản ghi lớn nhất, tiếp theo là Chevrolet, Honda và Hyundai. Thẻ ví dụ bên phải minh họa một bản ghi Ford F-350 năm 2025 với các thông số sử dụng và hai mức giá. Mỗi dòng như vậy là một trạng thái hiện tại của xe; dataset chưa lưu lịch sử của cùng một xe ở nhiều thời điểm.”

**Câu chuyển ý:** “Từ 12 cột nguồn, hệ thống lựa chọn và xây dựng các đặc trưng đầu vào cho model như sau.”

---

## Slide 10 — Các thuộc tính đưa vào mô hình

**Mục tiêu:** Phân biệt thông tin người dùng nhập, thông tin tham chiếu và đặc trưng do hệ thống tính toán.

**Thời lượng gợi ý:** 55–65 giây.

**Nội dung trọng tâm:**

- Mười thông tin người dùng nhập.
- Giá gốc trung vị theo hãng và dòng xe.
- Tuổi xe và km trung bình mỗi năm.
- Tổng cộng 13 đặc trưng cơ sở.
- Thêm tiến độ vòng đời để mỗi mốc có 14 kênh.
- Project chưa có feature importance hoặc SHAP.

**Lời thuyết trình gợi ý:**

“Mười trường trên giao diện được chuyển thành dữ liệu đầu vào, trong đó các trường dạng chữ được mã hóa bằng LabelEncoder. Hệ thống không yêu cầu người dùng nhập giá gốc. Thay vào đó, backend lấy giá gốc trung vị của đúng hãng và dòng xe trong dataset làm giá trị tham chiếu.

Hai đặc trưng mới được tính tự động là tuổi xe và số kilomet trung bình mỗi năm. Như vậy, mỗi xe có 13 đặc trưng cơ sở. Khi tạo chuỗi vòng đời, hệ thống thêm một giá trị tiến độ từ 0 đến 1, làm cho mỗi mốc có 14 kênh dữ liệu. Cần lưu ý rằng project chưa tính feature importance hoặc SHAP, nên danh sách trên chỉ thể hiện đầu vào của model, không phải thứ hạng nhân quả về mức độ ảnh hưởng đến giá.”

**Câu chuyển ý:** “Các đặc trưng này phải trải qua một quy trình tiền xử lý thống nhất trước khi được đưa vào mạng neural.”

---

## Slide 11 — Tiền xử lý dữ liệu

**Mục tiêu:** Giải thích pipeline theo đúng thứ tự thực thi và nhấn mạnh biện pháp tránh rò rỉ dữ liệu.

**Thời lượng gợi ý:** 60–75 giây.

**Nội dung trọng tâm:**

- Kiểm tra 12 cột bắt buộc và ép kiểu dữ liệu.
- Loại bỏ dòng thiếu, sai hoặc trùng.
- LabelEncoder cho bảy trường phân loại.
- Tính tuổi xe và km/năm.
- Chia train/validation/test theo tỷ lệ 80/10/10 với seed 42.
- Tạo chuỗi sáu mốc và chuẩn hóa bằng StandardScaler.
- Scaler chỉ được fit trên tập train.

**Lời thuyết trình gợi ý:**

“Pipeline bắt đầu bằng việc đọc CSV, kiểm tra đủ 12 cột, chuẩn hóa chuỗi ký tự và chuyển các cột số về đúng kiểu. Những dòng thiếu, sai kiểu, giá không hợp lệ hoặc trùng sẽ bị loại bỏ. Bảy trường phân loại được chuyển thành số bằng LabelEncoder; sau đó hệ thống tính tuổi xe và kilomet trung bình mỗi năm.

Dữ liệu được chia thành 80% train, 10% validation và 10% test với `random_state` bằng 42. Từ 13 đặc trưng cơ sở, hàm dùng chung trong `neural_features.py` tạo sáu trạng thái vòng đời: 0%, 20%, 40%, 60%, 80% và 100%. StandardScaler chỉ được fit trên tập train, rồi mới dùng để biến đổi validation, test và dữ liệu từ website. Cách làm này giúp hạn chế rò rỉ thông tin từ tập kiểm thử vào quá trình huấn luyện.”

**Câu chuyển ý:** “Sau bước tiền xử lý, tensor 6 nhân 14 được đưa vào kiến trúc CNN 1D kết hợp LSTM.”

---

## Slide 12 — Mô hình AI thực tế: CNN 1D + LSTM

**Mục tiêu:** Trình bày chính xác cấu trúc model đang được website sử dụng.

**Thời lượng gợi ý:** 75–90 giây.

**Nội dung trọng tâm:**

- Input có kích thước `(6, 14)`.
- Nhánh CNN: Conv1D 64 → BatchNorm → Conv1D 32 → Global Average Pooling.
- Nhánh LSTM: 48 unit.
- Trạng thái hiện tại: 14 giá trị ở mốc cuối.
- Hợp nhất 32 + 48 + 14 = 94 giá trị.
- Dense 64 → Dropout 0,15 → Dense 32 → Dense 1.
- Tổng cộng 26.529 tham số.
- Output là tỷ lệ giá trị còn lại, không phải số tiền trực tiếp.

**Lời thuyết trình gợi ý:**

“Model nhận tensor có sáu bước và 14 đặc trưng trên mỗi bước. Khi huấn luyện, GaussianNoise mức 0,02 tạo nhiễu nhỏ trên đầu vào đã chuẩn hóa để tăng tính ổn định.

Nhánh thứ nhất là CNN 1D. Tầng Conv1D đầu có 64 filter, tầng thứ hai có 32 filter, đều dùng kernel bằng 2. Sau Batch Normalization, Global Average Pooling rút tensor activation thành vector 32 chiều. Nhánh thứ hai là LSTM 48 unit, cung cấp vector trạng thái ẩn cuối gồm 48 giá trị. Model cũng lấy trực tiếp 14 đặc trưng của trạng thái xe ở mốc cuối.

Ba phần được ghép thành vector 94 chiều, đi qua Dense 64, Dropout 0,15, Dense 32 và Dense 1. Model có tổng cộng 26.529 tham số. Đầu ra là tỷ lệ giá bán trên giá gốc; backend giới hạn tỷ lệ từ 5% đến 120% rồi nhân với giá gốc để tạo giá dự đoán. Random Forest nằm trong thư mục con là phiên bản cũ và không thuộc luồng dự đoán hiện tại.”

**Câu chuyển ý:** “Để thấy rõ lý do kết hợp hai nhánh, slide tiếp theo giải thích vai trò riêng của CNN và LSTM.”

---

## Slide 13 — CNN và LSTM trong bài toán

**Mục tiêu:** Giải thích CNN 1D và LSTM đúng ngữ cảnh dữ liệu dạng bảng được chuyển thành chuỗi.

**Thời lượng gợi ý:** 65–80 giây.

**Nội dung trọng tâm:**

- Sáu mốc vòng đời từ 0% đến 100%.
- CNN 1D dùng kernel 2 để quan sát hai mốc kề nhau.
- LSTM đọc tuần tự và duy trì thông tin tích lũy.
- Hai nhánh tạo các biểu diễn bổ sung cho nhau.
- Chuỗi là dữ liệu tái tạo, chưa phải lịch sử thật.

**Lời thuyết trình gợi ý:**

“CNN trong dự án là **CNN 1D trên chuỗi**, không phải CNN xử lý ảnh xe. Kernel có kích thước 2 nên mỗi filter quan sát hai giai đoạn vòng đời kề nhau và toàn bộ 14 kênh tại các giai đoạn đó. Nhờ vậy, CNN có thể phản ứng với những mẫu thay đổi cục bộ, chẳng hạn tuổi và kilomet cùng tăng giữa hai mốc.

LSTM đọc lần lượt từ 0% đến 100%. Cơ chế cổng quên, cổng ghi và trạng thái bộ nhớ giúp mạng duy trì hoặc cập nhật các tín hiệu tích lũy qua chuỗi. CNN cung cấp 32 đặc trưng tổng hợp, còn LSTM cung cấp 48 đặc trưng tuần tự; hai biểu diễn được kết hợp với trạng thái hiện tại để dự đoán tỷ lệ giá trị còn lại.

Giới hạn quan trọng là sáu mốc được nội suy từ một bản ghi hiện tại. Đây chưa phải lịch sử giá hoặc lịch sử sử dụng thật của cùng một xe qua sáu thời điểm. Vì vậy, model đáp ứng mục tiêu nghiên cứu kiến trúc tuần tự nhưng cần dữ liệu dọc thực tế để kiểm chứng mạnh hơn.”

**Câu chuyển ý:** “Sau khi xác định kiến trúc, nhóm huấn luyện và lưu model theo quy trình sau.”

---

## Slide 14 — Quy trình huấn luyện mô hình

**Mục tiêu:** Trình bày các thiết lập huấn luyện, callback và artifact được tạo ra.

**Thời lượng gợi ý:** 55–70 giây.

**Nội dung trọng tâm:**

- Chia 13.676 train, 1.710 validation và 1.710 test.
- Adam với learning rate 0,001.
- Huber loss, batch size 128 và tối đa 80 epoch.
- ReduceLROnPlateau và EarlyStopping.
- Lần train hiện tại dừng ở 74 epoch.
- Lưu model, encoder, scaler và metrics.

**Lời thuyết trình gợi ý:**

“Sau khi chia dữ liệu, tập train có 13.676 mẫu; validation và test mỗi tập có 1.710 mẫu. Model được tối ưu bằng Adam với learning rate ban đầu là 0,001. Hàm mất mát Huber được lựa chọn để giảm ảnh hưởng quá mức của một số mẫu có sai số lớn. Batch size là 128 và số epoch tối đa là 80.

Trong quá trình train, ReduceLROnPlateau giảm learning rate khi validation loss không cải thiện sau bốn epoch. EarlyStopping dừng quá trình nếu validation loss không cải thiện sau tám epoch và khôi phục bộ trọng số tốt nhất. Lần huấn luyện hiện tại dừng ở epoch thứ 74. Sau đó hệ thống lưu model `.keras`, các LabelEncoder, feature scaler, target scaler và tệp metrics để Django sử dụng khi khởi động.”

**Câu chuyển ý:** “Các artifact này được tích hợp thành năm nhóm giao diện và chức năng chính trên website.”

---

## Slide 15 — Giao diện và chức năng hệ thống

**Mục tiêu:** Giới thiệu nhanh năm màn hình thực tế, tập trung vào giá trị chức năng thay vì mô tả chi tiết từng nút.

**Thời lượng gợi ý:** 60–75 giây.

**Nội dung trọng tâm:**

- Trang chủ: nhập thông số và nhận kết quả định giá.
- So sánh: dự đoán song song cho hai xe.
- Thống kê: tổng lượt, chỉ số model và phân bố lịch sử tra cứu.
- Lịch sử: hiển thị tối đa 50 lượt gần nhất của người dùng.
- Mô hình AI: heatmap CNN/LSTM dành cho tài khoản staff.

**Lời thuyết trình gợi ý:**

“Ảnh lớn bên trái là trang chủ. Người dùng chọn các thông số xe, gửi yêu cầu và nhận giá dự đoán, giá gốc, khoảng giá, khấu hao và độ tin cậy ngay trên cùng trang.

Giao diện so sánh cho phép nhập đồng thời hai chiếc xe và trình bày kết quả song song để hỗ trợ lựa chọn. Trang thống kê tổng hợp số lượt dự đoán, chỉ số model và các phân bố theo hãng, dòng xe, tình trạng hoặc nhiên liệu. Trang lịch sử yêu cầu đăng nhập và hiển thị tối đa 50 lượt gần nhất của chính người dùng.

Cuối cùng, trang Mô hình AI chỉ dành cho tài khoản có quyền staff. Trang này hiển thị activation thật từ tầng CNN và trạng thái ẩn của LSTM theo sáu giai đoạn, hỗ trợ giải thích và trình bày cách model phản ứng với một đầu vào cụ thể.”

**Câu chuyển ý:** “Từ góc nhìn người sử dụng, một yêu cầu dự đoán được xử lý qua năm bước chính.”

---

## Slide 16 — Quy trình người dùng dự đoán giá

**Mục tiêu:** Mô tả chính xác luồng request từ giao diện đến model và cơ sở dữ liệu.

**Thời lượng gợi ý:** 55–70 giây.

**Nội dung trọng tâm:**

- Nhập mười thông tin xe.
- Kiểm tra hãng, dòng xe, năm, kilomet và thông số kỹ thuật.
- Mã hóa, tạo đặc trưng và tensor `(1, 6, 14)`.
- Suy luận bằng CNN 1D + LSTM.
- Chạy Monte Carlo Dropout 20 lần để ước lượng độ bất định.
- Trả kết quả và lưu lịch sử.

**Lời thuyết trình gợi ý:**

“Đầu tiên, người dùng nhập mười thông tin xe trên form. Backend kiểm tra hãng và dòng xe, giới hạn năm sản xuất theo dòng xe, đồng thời kiểm tra số kilomet trong khoảng hợp lệ. Nhiên liệu và hộp số có thể được chuẩn hóa theo thông số thường gặp của dòng xe trong dataset.

Sau đó, các trường phân loại được mã hóa bằng encoder đã lưu; hệ thống lấy giá gốc trung vị, tính tuổi xe và kilomet mỗi năm, tạo chuỗi sáu bước rồi chuẩn hóa thành tensor `(1, 6, 14)`. Model thực hiện một lượt suy luận chính để tạo giá dự đoán. Tiếp theo, hệ thống nhân đầu vào thành 20 bản sao và chạy model với Dropout đang hoạt động để ước lượng độ dao động. Độ dao động này được kết hợp với MAE test để tạo chỉ số độ tin cậy từ 0% đến 99%.

Cuối cùng, website hiển thị giá, khoảng ±5%, khấu hao và độ tin cậy. Bản ghi dự đoán được lưu vào SQLite; người dùng đã đăng nhập có thể xem lịch sử cá nhân.”

**Câu chuyển ý:** “Hiệu quả của model trong lần huấn luyện hiện tại được thể hiện qua các chỉ số sau.”

---

## Slide 17 — Kết quả thực nghiệm

**Mục tiêu:** Diễn giải đúng ba chỉ số có thật và chủ động nêu những dữ liệu đánh giá chưa được lưu.

**Thời lượng gợi ý:** 70–90 giây.

**Nội dung trọng tâm:**

- R² = 99,65% trên 1.710 mẫu test.
- MAE = 24,85 triệu đồng.
- MAPE = 7,81%.
- 74 epoch và 26.529 tham số.
- Không có MSE, RMSE hoặc dự đoán từng mẫu trong artifact hiện hành.

**Lời thuyết trình gợi ý:**

“Trên tập test gồm 1.710 mẫu, model đạt R² là 99,65%. Chỉ số này cho biết model giải thích được phần lớn biến thiên giá trong chính tập kiểm thử hiện tại; đây không phải tỷ lệ dự đoán đúng tuyệt đối. MAE là 24,85 triệu đồng, nghĩa là sai lệch tuyệt đối trung bình giữa giá dự đoán và giá trong dataset khoảng 24,85 triệu. MAPE là 7,81%, thể hiện sai số tuyệt đối tương đối trung bình theo tỷ lệ.

Model được huấn luyện 74 epoch và có 26.529 tham số. Các chỉ số này được lấy nguyên từ `model_metrics.json`, không được tự tính lại hoặc làm tròn theo nguồn khác. Artifact hiện tại không lưu MSE, RMSE và không lưu cặp `y_true/y_pred` của từng mẫu, vì vậy nhóm không dựng biểu đồ giá thật–giá dự đoán hoặc tự tạo các chỉ số còn thiếu.

Kết quả R² cao cũng cần được đọc thận trọng vì một phần giá trong dataset đã được chuẩn hóa hoặc ước lượng theo quy tắc. Muốn khẳng định khả năng áp dụng ngoài thị trường, cần thêm một tập kiểm thử độc lập từ dữ liệu giao dịch mới.”

**Câu chuyển ý:** “Từ kết quả và quá trình triển khai, nhóm tổng hợp các ưu điểm và hạn chế chính của hệ thống.”

---

## Slide 18 — Ưu điểm và hạn chế

**Mục tiêu:** Đánh giá cân bằng, thể hiện nhóm hiểu cả giá trị lẫn giới hạn kỹ thuật của sản phẩm.

**Thời lượng gợi ý:** 65–80 giây.

**Nội dung trọng tâm:**

- Ưu điểm: pipeline end-to-end, phản hồi nhanh, nhiều chức năng, trực quan activation và có test.
- Hạn chế: chuỗi nội suy, dữ liệu có phần ước lượng, LabelEncoder, giá tham chiếu còn đơn giản và chưa có external test.

**Lời thuyết trình gợi ý:**

“Ưu điểm đầu tiên là dự án đã xây dựng được một quy trình end-to-end: từ dữ liệu, mô hình đến website. Hệ thống phản hồi nhanh, không chỉ trả giá mà còn có khoảng giá, khấu hao và độ tin cậy. Các chức năng so sánh, thống kê, lịch sử và xác thực người dùng giúp sản phẩm hoàn chỉnh hơn một trang demo dự đoán đơn lẻ. Ngoài ra, trang staff trực quan hóa activation thật và source có test cho chuỗi vòng đời, endpoint dự đoán và phân quyền.

Về hạn chế, chuỗi sáu mốc hiện là dữ liệu nội suy chứ chưa phải lịch sử thật. Dataset có một phần giá ước lượng, thiếu URL nguồn gốc và có 251 bản ghi năm 2027 cần rà soát. LabelEncoder biểu diễn danh mục bằng số nguyên nên có thể tạo cảm giác thứ tự không tồn tại; embedding là một hướng cải thiện. Giá gốc trung vị cũng chưa xét phiên bản động cơ, option hoặc khu vực. Cuối cùng, các chỉ số mới chỉ phản ánh tập test nội bộ, chưa có kiểm thử ngoài mẫu và giám sát sai số sau triển khai.”

**Câu chuyển ý:** “Những hạn chế trên cũng xác định rõ các hướng phát triển ưu tiên cho giai đoạn tiếp theo.”

---

## Slide 19 — Hướng phát triển

**Mục tiêu:** Đề xuất lộ trình khả thi, ưu tiên dữ liệu và đánh giá trước các tính năng mở rộng.

**Thời lượng gợi ý:** 55–70 giây.

**Nội dung trọng tâm:**

- Chuẩn hóa nguồn và cập nhật dữ liệu thị trường.
- Rà soát bản ghi tương lai và quản lý phiên bản dataset.
- Thu thập lịch sử thật của cùng một xe.
- Bổ sung external test, RMSE và giám sát drift.
- Thêm tình trạng nội/ngoại thất, bảo dưỡng, tai nạn, khu vực và hình ảnh.
- So sánh với baseline và chuẩn bị triển khai production.

**Lời thuyết trình gợi ý:**

“Hướng phát triển ưu tiên đầu tiên là chất lượng dữ liệu. Cần ghi rõ nguồn, thời điểm thu thập, khu vực và cập nhật giá thị trường định kỳ; đồng thời rà soát các bản ghi tương lai và quản lý phiên bản dataset.

Về mô hình, nhóm đề xuất thu thập lịch sử thật của cùng một xe qua nhiều thời điểm để kiểm chứng giá trị của LSTM. Quá trình đánh giá nên lưu dự đoán từng mẫu, bổ sung RMSE, dùng tập kiểm thử độc lập và theo dõi data drift sau triển khai. Các thuộc tính như nội thất, ngoại thất, lịch sử bảo dưỡng, tai nạn, khu vực và ảnh xe có thể giúp phản ánh tình trạng thực tế tốt hơn.

Ngoài ra, CNN 1D + LSTM cần được so sánh công bằng với các baseline như Random Forest hoặc XGBoost trên cùng một cách chia dữ liệu. Khi chuyển sang production, hệ thống cần tắt chế độ DEBUG, củng cố bảo mật, chuẩn hóa API và bổ sung dashboard giám sát.”

**Câu chuyển ý:** “Từ toàn bộ quá trình trên, nhóm xin tổng kết những kết quả chính của đề tài.”

---

## Slide 20 — Kết luận, cảm ơn và hỏi đáp

**Mục tiêu:** Kết thúc rõ ràng, khẳng định kết quả đạt được nhưng không phóng đại khả năng ứng dụng.

**Thời lượng gợi ý:** 40–55 giây.

**Nội dung trọng tâm:**

- Hoàn thành pipeline CNN 1D + LSTM và artifact triển khai.
- Hoàn thành website dự đoán, so sánh, thống kê, lịch sử và trực quan mô hình.
- Giá trị sử dụng là hỗ trợ tham khảo.
- Cần dữ liệu mới và kiểm thử ngoài mẫu để tiến tới ứng dụng thực tế.

**Lời thuyết trình gợi ý:**

“Qua đề tài, nhóm đã xây dựng được pipeline xử lý dữ liệu và mô hình CNN 1D kết hợp LSTM, lưu đầy đủ các artifact để tái sử dụng khi triển khai. Model đã được tích hợp vào website Django với các chức năng dự đoán, so sánh hai xe, thống kê, lịch sử theo người dùng và phòng trực quan hóa mô hình dành cho quản trị viên.

Kết quả cho thấy hệ thống có tiềm năng hỗ trợ tra cứu và tham khảo giá xe nhanh chóng. Tuy nhiên, để sử dụng trong môi trường thực tế, cần tiếp tục cải thiện chất lượng dữ liệu, thu thập dữ liệu thị trường mới và đánh giá trên tập ngoài mẫu. Nhóm xin chân thành cảm ơn thầy/cô và các bạn đã lắng nghe. Nhóm xin sẵn sàng tiếp nhận câu hỏi và trao đổi.”

**Kết thúc:** Dừng lại, hướng về người nghe và mời đặt câu hỏi: “Nhóm xin mời thầy/cô và các bạn đặt câu hỏi.”

---

## Các câu nhấn mạnh nên sử dụng khi phản biện

- “CNN trong dự án là Conv1D theo trục sáu giai đoạn vòng đời, không phải CNN xử lý ảnh.”
- “LSTM học trên chuỗi vòng đời được tái tạo có thứ tự; đây chưa phải lịch sử thật của cùng một xe.”
- “Model dự đoán tỷ lệ giá trị còn lại, sau đó backend nhân tỷ lệ với giá gốc tham chiếu để tạo giá tiền.”
- “R² 99,65% là hệ số xác định trên tập test hiện tại, không phải cam kết độ chính xác 99,65% ngoài thị trường.”
- “Độ tin cậy kết hợp dao động từ 20 lần Monte Carlo Dropout với MAE test; đây là chỉ báo kỹ thuật, không phải xác suất chắc chắn giá giao dịch đúng.”
- “Random Forest trong thư mục con là phiên bản cũ; luồng website hiện tại nạp `car_cnn_lstm.keras`.”
- “Những chỉ số hoặc dữ liệu không có trong artifact, như MSE, RMSE và dự đoán từng mẫu, không được nhóm tự tạo.”
