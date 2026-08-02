# Kịch bản thuyết trình chi tiết

## Đề tài: Dự đoán giá xe ô tô cũ tích hợp AI

### Thông tin sử dụng

- Số lượng: 20 slide, tỉ lệ 16:9.
- Thời lượng phù hợp: khoảng 17–20 phút, chưa gồm phần hỏi đáp.
- Ngôn ngữ: tiếng Việt, diễn giải theo hướng chuyên nghiệp, rõ ý và đúng trọng tâm.
- Mỗi slide chỉ trình bày một thông điệp chính; không đọc nguyên văn toàn bộ chữ trên màn hình.
- Các số liệu trong kịch bản được lấy từ source code, `cars_dataset.csv`, `model_metrics.json` và `neural_model_metrics.json`.
- Mô hình dự đoán giá được ưu tiên trong hệ thống hiện tại là **Extra Trees Regressor + TargetEncoder**.
- **CNN 1D + LSTM có thật và đã được huấn luyện**, nhưng trong luồng hiện tại chủ yếu phục vụ trực quan hóa activation cho ADMIN và làm phương án dự phòng. Không trình bày CNN–LSTM là model dự đoán chính.
- Toàn bộ 16.845 nhãn giá hiện có đều được đánh dấu `gia_uoc_luong`; vì vậy không khẳng định kết quả đã đại diện cho giá giao dịch thực tế trên thị trường.

### Cách trình bày chung

1. Mở đầu bằng vấn đề thực tế, sau đó mới chuyển sang kỹ thuật.
2. Khi nói về sơ đồ, chỉ vào từng khối theo đúng chiều mũi tên.
3. Khi nói về kết quả, đọc cả sai số và điều kiện đánh giá; không chỉ nhấn mạnh R² cao.
4. Dùng cụm từ “mức giá tham khảo”, “kết quả trên dataset hiện tại” và “chỉ số độ ổn định” thay cho các khẳng định tuyệt đối.
5. Các câu chuyển ý dưới đây giúp bài nói liền mạch, tránh dừng đột ngột giữa hai slide.

---

## Slide 1 — Trang bìa

**Thời lượng gợi ý:** 35–45 giây.

**Mục tiêu của slide:** Giới thiệu đề tài, sản phẩm, đơn vị thực hiện và định hướng chính của bài thuyết trình.

**Nội dung xuất hiện trên slide:**

- Tiêu đề lớn: **DỰ ĐOÁN GIÁ XE Ô TÔ CŨ TÍCH HỢP AI**.
- Đồ án ngành Công nghệ Thông tin — Môn Lập trình Python.
- Trường Đại học Phan Thiết — Khoa Công nghệ Thông tin.
- Tên sản phẩm: ValuDrive AI.
- Lâm Đồng, năm 2026.

**Cách trình bày hình ảnh:** Ảnh xe nằm bên phải để tạo điểm nhìn; vùng xanh đậm bên trái dành cho tên đề tài. Không cần diễn giải chi tiết ảnh ở slide này.

**Lời thuyết trình gợi ý:**

“Kính chào thầy/cô và các bạn. Nhóm chúng em xin trình bày đề tài **Dự đoán giá xe ô tô cũ tích hợp AI**, được thực hiện trong môn Lập trình Python, Khoa Công nghệ Thông tin, Trường Đại học Phan Thiết. Sản phẩm của đề tài có tên là **ValuDrive AI**. Hệ thống được xây dựng dưới dạng website, cho phép người dùng nhập thông tin một chiếc xe, nhận mức giá tham khảo từ mô hình học máy và sử dụng thêm các chức năng như so sánh xe, theo dõi lịch sử và tham khảo tin đăng trên marketplace. Trong phần trình bày, nhóm sẽ lần lượt giới thiệu bài toán, dữ liệu, mô hình thực tế, kết quả đánh giá và sản phẩm đã hoàn thiện.”

**Điểm cần nhấn mạnh:** Đây là một hệ thống hỗ trợ tham khảo giá, không phải công cụ xác nhận giá giao dịch.

**Câu chuyển:** “Trước khi đi vào nội dung chuyên môn, nhóm xin giới thiệu các thành viên thực hiện đề tài.”

---

## Slide 2 — Thành viên nhóm

**Thời lượng gợi ý:** 30–40 giây.

**Mục tiêu của slide:** Giới thiệu nhóm thực hiện và giảng viên hướng dẫn một cách ngắn gọn, trang trọng.

**Nội dung xuất hiện trên slide:**

- Nguyễn Duy Khang — K15THO0013.
- Huỳnh Hoài Mong — K15THO0016.
- Phạm Văn Quỳnh — K15THO0024.
- Giảng viên hướng dẫn: ThS. Nguyễn Hải Đăng.

**Lời thuyết trình gợi ý:**

“Nhóm thực hiện đề tài gồm ba thành viên: bạn **Nguyễn Duy Khang**, mã số sinh viên K15THO0013; bạn **Huỳnh Hoài Mong**, mã số sinh viên K15THO0016; và bạn **Phạm Văn Quỳnh**, mã số sinh viên K15THO0024. Trong quá trình thực hiện, các thành viên cùng tham gia chuẩn bị và kiểm tra dữ liệu, nghiên cứu mô hình, phát triển website, kiểm thử chức năng và hoàn thiện báo cáo. Đề tài được thực hiện dưới sự hướng dẫn của **ThS. Nguyễn Hải Đăng**.”

**Điểm cần nhấn mạnh:** Không cần trình bày dài về phân công nếu slide không thể hiện bảng phân công cụ thể.

**Câu chuyển:** “Để xây dựng sản phẩm, nhóm sử dụng các công nghệ và thư viện sau đây.”

---

## Slide 3 — Môi trường thực thi và công nghệ sử dụng

**Thời lượng gợi ý:** 55–65 giây.

**Mục tiêu của slide:** Cho người nghe thấy rõ stack công nghệ thực tế và vai trò của từng nhóm thư viện.

**Nội dung xuất hiện trên slide:**

- Web: Python 3, Django 4.2+, HTML, CSS và JavaScript.
- Dữ liệu: pandas, NumPy và joblib.
- AI: scikit-learn 1.9, TensorFlow/Keras 2.20.
- Lưu trữ: SQLite; ảnh tin đăng sử dụng `ImageField` và Pillow.
- Ba mô hình có trong project:
  - Extra Trees + TargetEncoder — dự đoán giá chính.
  - CNN 1D + LSTM — trực quan hóa activation và dự phòng.
  - TF-IDF ký tự + Logistic Regression — phân tích cảm xúc đánh giá.
- Hệ điều hành triển khai và IDE không được khai báo trong source.

**Cách chỉ vào slide:** Trình bày lần lượt ba thẻ phía trên từ trái sang phải, sau đó mới nói đến hai khối phía dưới.

**Lời thuyết trình gợi ý:**

“Về tầng ứng dụng, project được phát triển bằng **Python và Django**, giao diện sử dụng HTML, CSS và JavaScript. Việc đọc, xử lý và tổng hợp dữ liệu được thực hiện bằng **pandas và NumPy**; các pipeline scikit-learn được lưu và nạp lại bằng **joblib**. Cơ sở dữ liệu mặc định của ứng dụng là **SQLite**, còn hình ảnh tin đăng được quản lý thông qua `ImageField` và thư viện Pillow.

Về AI, project có ba nhóm mô hình. **Extra Trees kết hợp TargetEncoder** là pipeline được ưu tiên để tạo giá dự đoán. **CNN 1D kết hợp LSTM** được dùng cho trang trực quan hóa mô hình của quản trị viên và làm phương án dự phòng. Mô hình thứ ba là **TF-IDF ký tự kết hợp Logistic Regression**, phục vụ phân tích cảm xúc của nội dung đánh giá. Source code không ghi rõ hệ điều hành triển khai và IDE, vì vậy nhóm không tự bổ sung hai thông tin này.”

**Điểm cần nhấn mạnh:** Phân biệt rõ Extra Trees và CNN–LSTM ngay từ đầu để tránh mâu thuẫn ở các slide sau.

**Câu chuyển:** “Các thành phần vừa nêu được kết nối trong kiến trúc tổng thể của ValuDrive AI như sau.”

---

## Slide 4 — Sơ đồ tổng thể hệ thống

**Thời lượng gợi ý:** 65–80 giây.

**Mục tiêu của slide:** Giúp người nghe hiểu toàn bộ đường đi của dữ liệu từ giao diện đến model, kết quả và cơ sở dữ liệu.

**Nội dung sơ đồ:**

1. Trình duyệt và Django template.
2. Django server: URL, view, xác thực và kiểm tra dữ liệu.
3. Pipeline định giá: TargetEncoder + Extra Trees 150 cây.
4. Kết quả: giá dự đoán, khoảng ±5%, khấu hao và độ tin cậy.
5. SQLite: lịch sử dự đoán, tin đăng, đánh giá và dữ liệu giá thị trường.
6. Artifact triển khai: `car_extra_trees.pkl`, `model_metrics.json`.
7. Phòng mô hình ADMIN: CNN 1D + LSTM và endpoint activation.

**Cách trình bày sơ đồ:** Chỉ theo chiều từ trái sang phải ở hàng trên. Sau đó giải thích ba khối phụ ở hàng dưới.

**Lời thuyết trình gợi ý:**

“Luồng chính bắt đầu từ trình duyệt. Người dùng nhập thông tin trên giao diện và gửi request đến Django. Tại tầng server, hệ thống xác thực quyền truy cập, kiểm tra dữ liệu đầu vào và chuyển thông tin hợp lệ đến pipeline định giá. TargetEncoder biến các trường dạng chữ thành dữ liệu số; Extra Trees sau đó dự đoán tỷ lệ giá trị còn lại và quy đổi thành giá tiền. Kết quả trả về gồm giá dự đoán, khoảng giá ±5%, tỷ lệ khấu hao và độ tin cậy.

Song song với luồng này, SQLite lưu lịch sử dự đoán, tin đăng, đánh giá và dữ liệu mặt bằng giá. Artifact Extra Trees được nạp trực tiếp khi server khởi động. Riêng phòng mô hình dành cho ADMIN sử dụng artifact CNN–LSTM để đọc activation thật, nhưng không thay thế pipeline Extra Trees trong điều kiện hoạt động bình thường.”

**Điểm cần nhấn mạnh:** Website không gọi một API AI bên ngoài; model được lưu trong project và nạp tại server Django.

**Câu chuyển:** “Ở trung tâm của luồng xử lý là mô hình AI, có nhiệm vụ biến các đặc trưng xe thành mức giá tham khảo.”

---

## Slide 5 — Vai trò của mô hình AI

**Thời lượng gợi ý:** 60–70 giây.

**Mục tiêu của slide:** Giải thích rõ đầu vào, quá trình biến đổi và đầu ra của model theo ngôn ngữ dễ hiểu.

**Nội dung sơ đồ:**

1. Mười trường do người dùng nhập.
2. Backend bổ sung giá gốc tham chiếu, tuổi xe và km trung bình mỗi năm.
3. TargetEncoder mã hóa bảy trường phân loại.
4. Extra Trees gồm 150 cây học quan hệ phi tuyến.
5. Model dự đoán tỷ lệ `giá bán / giá gốc`.
6. Hệ thống trả giá, khoảng ±5%, khấu hao và độ tin cậy.

**Lời thuyết trình gợi ý:**

“Người dùng cung cấp mười nhóm thông tin gồm hãng xe, dòng xe, năm sản xuất, số kilomet đã đi, nhiên liệu, hộp số, tình trạng, số chủ sở hữu, xuất xứ và màu xe. Backend lấy thêm **giá gốc tham chiếu** của đúng hãng–dòng từ dataset, sau đó tính **tuổi xe** và **số kilomet trung bình mỗi năm**. Như vậy model nhận tổng cộng 13 đặc trưng.

Model không học trực tiếp số tiền cuối cùng. Thay vào đó, nó dự đoán **tỷ lệ giá bán trên giá gốc**. Tỷ lệ được giới hạn trong khoảng từ 5% đến 120%, rồi nhân với giá gốc để tạo giá dự đoán. Cách thiết kế này phù hợp hơn khi dataset có các xe thuộc nhiều phân khúc giá khác nhau. Đầu ra cuối cùng còn có khoảng giá ±5%, tỷ lệ khấu hao và một chỉ số thể hiện độ ổn định của dự đoán.”

**Điểm cần nhấn mạnh:** Độ tin cậy là chỉ số tham khảo về độ ổn định giữa các cây, không phải xác suất chắc chắn xe sẽ bán đúng mức giá đó.

**Câu chuyển:** “Bài toán này được lựa chọn vì việc định giá xe cũ trong thực tế có nhiều khó khăn.”

---

## Slide 6 — Lý do chọn đề tài

**Thời lượng gợi ý:** 45–55 giây.

**Mục tiêu của slide:** Trình bày vấn đề thực tiễn trước khi đi sâu vào mục tiêu kỹ thuật.

**Bốn ý chính trên slide:**

- Nhu cầu tham khảo giá xe cũ ngày càng lớn.
- Giá xe chịu ảnh hưởng đồng thời của nhiều yếu tố.
- Định giá thủ công phụ thuộc kinh nghiệm và khó nhất quán.
- AI có khả năng xử lý nhiều yếu tố nhanh và đồng nhất.

**Lời thuyết trình gợi ý:**

“Thị trường xe đã qua sử dụng có nhu cầu tham khảo giá rất lớn, nhưng giá một chiếc xe không chỉ phụ thuộc vào năm sản xuất. Cùng một dòng xe, mức giá còn thay đổi theo số kilomet, tình trạng, nguồn gốc, số chủ và nhiều đặc điểm khác. Khi định giá hoàn toàn bằng kinh nghiệm, kết quả dễ phụ thuộc chủ quan và khó duy trì sự nhất quán giữa nhiều trường hợp.

Từ vấn đề đó, nhóm lựa chọn học máy để tổng hợp đồng thời nhiều đặc trưng và đưa ra một mức giá tham khảo nhanh. AI ở đây đóng vai trò hỗ trợ quyết định, giúp người mua và người bán có thêm cơ sở so sánh trước khi kiểm tra xe thực tế.”

**Điểm cần nhấn mạnh:** Không nói AI thay thế hoàn toàn chuyên gia hoặc việc kiểm tra xe.

**Câu chuyển:** “Từ nhu cầu trên, nhóm xác định các mục tiêu và phạm vi triển khai cụ thể.”

---

## Slide 7 — Mục tiêu và phạm vi thực hiện

**Thời lượng gợi ý:** 60–70 giây.

**Mục tiêu của slide:** Nêu rõ đề tài giải quyết những gì và chủ động giới hạn những gì chưa giải quyết.

**Mục tiêu bên trái:**

- Xây dựng pipeline dự đoán giá xe cũ từ dữ liệu bảng.
- Đánh giá model bằng nhiều cách chia tập và bốn chỉ số.
- Tích hợp model vào website Django dễ sử dụng.
- Phát triển dự đoán, so sánh, thống kê, lịch sử và marketplace.

**Phạm vi bên phải:**

- 52 hãng, 790 cặp hãng–dòng, năm sản xuất 1985–2026.
- Dữ liệu có cấu trúc; chưa phân tích hư hỏng trực tiếp từ ảnh.
- Kết quả chỉ là mức giá tham khảo.
- Nhãn giá hiện tại đều là giá ước lượng.

**Lời thuyết trình gợi ý:**

“Về mục tiêu kỹ thuật, nhóm xây dựng một pipeline hoàn chỉnh từ dữ liệu, tiền xử lý, huấn luyện, đánh giá đến tích hợp website. Model được kiểm tra bằng nhiều cách chia tập thay vì chỉ dùng một tập test ngẫu nhiên. Về sản phẩm, website hỗ trợ dự đoán, so sánh hai xe, theo dõi thống kê, lưu lịch sử và quản lý marketplace.

Về phạm vi, dataset bao phủ 52 hãng và 790 cặp hãng–dòng trong giai đoạn 1985–2026. Tuy nhiên dữ liệu chủ yếu là thuộc tính dạng bảng, chưa phản ánh đầy đủ ngoại thất, nội thất, lịch sử tai nạn hoặc bảo dưỡng. Đặc biệt, nhãn giá trong dataset hiện đều là giá ước lượng. Vì vậy nhóm xác định rõ kết quả của hệ thống là giá tham khảo.”

**Điểm cần nhấn mạnh:** Việc nêu giới hạn chủ động thể hiện cách đánh giá khoa học, không làm giảm giá trị của đề tài.

**Câu chuyển:** “Tiếp theo, nhóm trình bày cụ thể quy mô và cấu trúc của dataset.”

---

## Slide 8 — Dataset: quy mô, cấu trúc và nguồn nhãn

**Thời lượng gợi ý:** 75–90 giây.

**Mục tiêu của slide:** Trình bày số liệu dataset và giải thích rõ nguồn nhãn giá để người nghe hiểu đúng kết quả model.

**Số liệu trên slide:**

- 16.845 bản ghi hợp lệ.
- 13 cột dữ liệu nguồn.
- 52 hãng xe.
- 790 cặp hãng–dòng.
- Năm sản xuất từ 1985 đến 2026.
- Giá bán nhỏ nhất 41,72 triệu; lớn nhất 3.424,39 triệu; trung bình 599,96 triệu VNĐ.
- Phân bố nhiên liệu:
  - Xăng: 13.708 bản ghi — 81,4%.
  - Dầu: 1.446 — 8,6%.
  - Hybrid: 1.038 — 6,2%.
  - Điện: 653 — 3,9%.
- 16.845/16.845 dòng có `nguon_gia = gia_uoc_luong`.

**Lời thuyết trình gợi ý:**

“Dataset sau khi kiểm tra có **16.845 bản ghi và 13 cột nguồn**, bao phủ 52 hãng cùng 790 cặp hãng–dòng. Các hãng có nhiều bản ghi nhất gồm Toyota, Ford, Chevrolet, Honda và Hyundai. Xe sử dụng nhiên liệu xăng chiếm hơn 81%, nên phân bố dữ liệu chưa cân bằng tuyệt đối giữa các nhóm nhiên liệu. Dải giá rất rộng, từ khoảng 41,72 triệu đến hơn 3.424 triệu đồng.

Điểm quan trọng nhất nằm ở khối bên phải: toàn bộ 16.845 bản ghi đều được đánh dấu là **giá ước lượng**, chưa có bản ghi nào được xác nhận là giá giao dịch thực tế. Vì vậy, kết quả đánh giá sau đây cho biết model học bộ dữ liệu hiện tại tốt đến mức nào; chưa thể xem đó là bằng chứng đầy đủ về độ chính xác trên thị trường thực.”

**Điểm cần nhấn mạnh:** Đây là lưu ý quan trọng nhất của phần dữ liệu và nên nói chậm, rõ ràng.

**Không nên nói:** “Dataset gồm 16.845 giao dịch thật” hoặc “giá trong dataset là giá thị trường đã xác nhận”.

**Câu chuyển:** “Từ dataset này, pipeline tạo 13 đặc trưng đầu vào và model sử dụng mỗi đặc trưng với mức độ khác nhau.”

---

## Slide 9 — Các đặc trưng ảnh hưởng đến dự đoán

**Thời lượng gợi ý:** 65–75 giây.

**Mục tiêu của slide:** Giải thích model sử dụng những thuộc tính nào và đưa ra feature importance thực tế từ artifact.

**Cấu trúc 13 đặc trưng:**

- Bảy biến phân loại: hãng xe, dòng xe, nhiên liệu, hộp số, tình trạng, xuất xứ và màu xe.
- Sáu biến số: năm sản xuất, km đã đi, số chủ sở hữu, giá gốc tham chiếu, tuổi xe và km trung bình mỗi năm.

**Feature importance nổi bật:**

- Năm sản xuất: 25,0%.
- Tuổi xe: 22,0%.
- Tình trạng xe: 21,5%.
- Dòng xe: 14,5%.
- Hãng xe: 6,8%.
- Số km đã đi: 6,6%.
- Giá gốc tham chiếu: 1,8%.
- Xuất xứ: 0,6%.
- Số chủ sở hữu: 0,5%.

**Lời thuyết trình gợi ý:**

“Biểu đồ này không phải số liệu minh họa mà được trích trực tiếp từ `feature_importances_` của model Extra Trees đã lưu. Ba đặc trưng có mức đóng góp nổi bật nhất là **năm sản xuất, tuổi xe và tình trạng xe**. Tiếp theo là dòng xe, hãng xe và số kilomet đã đi.

Tuy nhiên, cần đọc biểu đồ một cách thận trọng. Năm sản xuất và tuổi xe có quan hệ toán học trực tiếp, nên mức importance của chúng có thể chia sẻ hoặc thay thế lẫn nhau giữa các cây. Feature importance cho biết model sử dụng tín hiệu nào nhiều hơn, nhưng không chứng minh quan hệ nhân quả hoặc cho biết riêng một đặc trưng làm giá tăng, giảm bao nhiêu triệu đồng.”

**Điểm cần nhấn mạnh:** Biểu đồ mô tả hành vi model, không phải bảng quy tắc định giá cố định.

**Câu chuyển:** “Trước khi đưa các đặc trưng vào model, dữ liệu được kiểm tra và biến đổi theo quy trình sau.”

---

## Slide 10 — Tiền xử lý dữ liệu

**Thời lượng gợi ý:** 60–70 giây.

**Mục tiêu của slide:** Mô tả pipeline làm sạch và tạo đặc trưng, đồng thời cho thấy cách hạn chế lỗi dữ liệu.

**Sáu bước trên sơ đồ:**

1. Đọc `cars_dataset.csv` bằng UTF-8-SIG.
2. Kiểm tra cột bắt buộc và chuyển kiểu dữ liệu.
3. Phát hiện giá không hợp lệ, km âm, số chủ nhỏ hơn 1.
4. Loại dữ liệu trùng và năm sản xuất tương lai.
5. Tạo tuổi xe, km/năm và nhóm `hãng|dòng`.
6. TargetEncoder năm fold cho biến phân loại; biến số được giữ nguyên.

**Kết quả audit của lần huấn luyện đã lưu:**

- 0 dòng thiếu hoặc không hợp lệ bị loại.
- 0 dòng năm tương lai bị loại.
- 0 dòng trùng bị loại.
- 16.845 dòng hợp lệ được dùng.

**Lời thuyết trình gợi ý:**

“Pipeline bắt đầu bằng việc kiểm tra đầy đủ schema, chuẩn hóa dữ liệu chữ và chuyển các cột số về đúng kiểu. Những trường hợp giá không dương, số kilomet âm, số chủ không hợp lệ, năm sản xuất tương lai hoặc bản ghi trùng sẽ bị loại. Sau đó hệ thống tạo tuổi xe và số kilomet trung bình mỗi năm, đồng thời tạo khóa nhóm hãng–dòng phục vụ phép chia tập.

Bảy biến phân loại được xử lý bằng **TargetEncoder năm fold**. Cách mã hóa theo fold giúp giảm nguy cơ sử dụng trực tiếp thông tin mục tiêu của chính bản ghi đang được biến đổi. Báo cáo audit hiện tại cho thấy file đầu vào đã được chuẩn bị sạch: toàn bộ 16.845 dòng đều vượt qua bước kiểm tra.”

**Điểm cần nhấn mạnh:** “Không có dòng bị loại” nghĩa là dataset đầu vào hiện đã sạch theo các quy tắc đã lập trình, không có nghĩa dữ liệu hoàn toàn không có sai lệch nghiệp vụ.

**Câu chuyển:** “Dữ liệu sau tiền xử lý được đưa vào Extra Trees — mô hình dự đoán chính của website.”

---

## Slide 11 — Mô hình chính: Extra Trees Regressor + TargetEncoder

**Thời lượng gợi ý:** 75–90 giây.

**Mục tiêu của slide:** Trình bày chính xác pipeline model đang tạo giá dự đoán cho người dùng.

**Thông số trên slide:**

- Target: `giá bán / giá gốc`, giới hạn 5–120%.
- TargetEncoder: `smooth=auto`, 5-fold, `random_state=42`.
- ExtraTreesRegressor:
  - 150 cây.
  - `min_samples_leaf=3`.
  - `max_features=1.0`.
  - `n_jobs=-1`.
- Độ tin cậy kết hợp độ phân tán giữa các cây với MAE test.

**Lời thuyết trình gợi ý:**

“Mô hình dự đoán chính là **Extra Trees Regressor**. Đây là một mô hình tổ hợp gồm nhiều cây quyết định, trong đó quá trình chọn ngưỡng được ngẫu nhiên hóa mạnh hơn Random Forest. Kết quả cuối là trung bình dự đoán của 150 cây. Cấu hình `min_samples_leaf=3` giúp hạn chế việc mỗi lá chỉ ghi nhớ một mẫu riêng lẻ, còn `n_jobs=-1` cho phép tận dụng các lõi CPU khi huấn luyện và suy luận.

Pipeline dự đoán tỷ lệ giá bán trên giá gốc thay vì số tiền trực tiếp. Khi tính độ tin cậy, hệ thống lấy dự đoán riêng của từng cây, đo độ lệch chuẩn giữa 150 kết quả, sau đó kết hợp với MAE test để ước lượng mức bất định tương đối. Chỉ số này giúp so sánh độ ổn định giữa các trường hợp, nhưng chưa phải xác suất được hiệu chỉnh theo thống kê.”

**Ưu điểm cần nêu:** Phù hợp dữ liệu bảng, học quan hệ phi tuyến, suy luận nhanh và không yêu cầu chuẩn hóa thang đo phức tạp.

**Hạn chế cần nêu:** Phụ thuộc mạnh vào chất lượng nhãn và khó ngoại suy khi gặp vùng dữ liệu hoàn toàn mới.

**Câu chuyển:** “Bên cạnh Extra Trees, project còn có CNN 1D kết hợp LSTM; vai trò của mô hình này cần được giải thích riêng.”

---

## Slide 12 — CNN 1D + LSTM: có thật nhưng không phải nhánh ưu tiên

**Thời lượng gợi ý:** 85–100 giây.

**Mục tiêu của slide:** Chứng minh CNN–LSTM thật sự tồn tại trong source, đồng thời tránh trình bày sai vai trò của nó.

**Kiến trúc trên slide:**

- Đầu vào `(6, 14)`.
- Sáu mốc vòng đời: 0%, 20%, 40%, 60%, 80%, 100%.
- Mỗi bước có 13 đặc trưng xe và một giá trị tiến độ.
- Nhánh CNN: Conv1D 64 → BatchNorm → Conv1D 32 → GlobalAveragePooling.
- Nhánh LSTM: 48 memory units.
- Ghép 32 CNN + 48 LSTM + 14 trạng thái hiện tại = vector 94 chiều.
- Dense 64 → Dropout → Dense 32 → một đầu ra tỷ lệ giá trị còn lại.
- 26.529 tham số; metrics lưu 74 epoch trên 17.096 mẫu của lần train trước.

**Lời thuyết trình gợi ý:**

“CNN 1D và LSTM trong project là mô hình thật, được định nghĩa trong `train_model.py` và lưu tại `car_cnn_lstm.keras`. CNN ở đây **không xử lý ảnh**. Phép tích chập chạy theo trục sáu giai đoạn vòng đời, còn 14 thuộc tính tại mỗi bước được xem như các kênh dữ liệu. Nhánh CNN học mẫu thay đổi cục bộ giữa các giai đoạn kề nhau; nhánh LSTM tổng hợp tác động tích lũy theo thứ tự từ 0% đến 100% vòng đời.

Hai nhánh được ghép với trạng thái hiện tại rồi đưa qua các tầng Dense để dự đoán tỷ lệ giá trị còn lại. Tuy nhiên chuỗi sáu bước được tái tạo từ một snapshot hiện tại bằng cách tăng dần tuổi xe, số kilomet và số chủ; đây chưa phải lịch sử giao dịch thật của cùng một chiếc xe. Trong website hiện tại, khi `car_extra_trees.pkl` nạp thành công, Extra Trees được ưu tiên. CNN–LSTM chủ yếu cung cấp activation thật cho trang ADMIN và làm phương án dự phòng.”

**Thông tin tham khảo khi bị hỏi về metrics CNN–LSTM:** File `neural_model_metrics.json` lưu MAE 24,85 triệu, MAPE 7,81% và R² 99,65%; đây là một lần train khác trên 17.096 mẫu, không dùng làm kết quả chính của slide 14.

**Không nên nói:** “CNN phân tích ảnh xe” hoặc “LSTM học lịch sử giao dịch thật”.

**Câu chuyển:** “Sau khi lựa chọn Extra Trees làm pipeline triển khai, nhóm đánh giá model bằng ba kịch bản khác nhau.”

---

## Slide 13 — Quy trình huấn luyện, đánh giá và lưu mô hình

**Thời lượng gợi ý:** 65–80 giây.

**Mục tiêu của slide:** Trình bày sự tách biệt giữa bước đánh giá model và bước huấn luyện artifact triển khai.

**Luồng trên slide:**

`Dataset → tiền xử lý → ba phép chia → huấn luyện → đánh giá → train lại toàn bộ → lưu artifact → tích hợp Django`

**Ba phép chia:**

- Ngẫu nhiên: 80% train, 10% validation, 10% test.
- Theo thời gian:
  - Train: năm sản xuất trước 2025.
  - Validation: năm 2025.
  - Test: năm 2026.
- Hãng–dòng chưa gặp: GroupShuffleSplit theo khóa `hang_xe|ten_xe`.

**Artifact được lưu:**

- `car_extra_trees.pkl`.
- `model_metrics.json`.

**Lời thuyết trình gợi ý:**

“Sau tiền xử lý, model được đánh giá trên ba kịch bản. Phép chia ngẫu nhiên kiểm tra hiệu quả khi train và test có phân bố tương tự. Phép chia theo thời gian giữ toàn bộ xe năm 2026 cho test, giúp mô phỏng trường hợp dự đoán dữ liệu mới hơn. Phép chia theo nhóm đảm bảo các cặp hãng–dòng trong test chưa xuất hiện ở train, qua đó kiểm tra mức tổng quát cho dòng xe lạ.

Sau khi thu được metrics, pipeline triển khai được huấn luyện lại trên toàn bộ dữ liệu hợp lệ. Model và báo cáo đánh giá được lưu thành artifact để Django nạp khi khởi động. Việc train lại trên toàn bộ dữ liệu chỉ dùng cho triển khai; các chỉ số vẫn được lấy từ những lần đánh giá tách biệt trước đó.”

**Điểm cần nhấn mạnh:** Không lấy kết quả đánh giá trên chính dữ liệu dùng để fit model triển khai cuối cùng.

**Câu chuyển:** “Ba kịch bản tạo ra mức sai số khác nhau, thể hiện rõ trong kết quả thực nghiệm.”

---

## Slide 14 — Kết quả thực nghiệm

**Thời lượng gợi ý:** 90–110 giây.

**Mục tiêu của slide:** Trình bày kết quả có bối cảnh, không chỉ chọn chỉ số đẹp nhất.

**Kịch bản ngẫu nhiên:**

- 1.685 mẫu test.
- MAE: 8,72 triệu VNĐ.
- MAPE: 2,54%.
- RMSE: 21,98 triệu VNĐ.
- R²: 99,89%.

**Kịch bản theo thời gian — kết quả chính:**

- 4.173 mẫu test, gồm xe năm 2026.
- MAE: 46,21 triệu VNĐ.
- MAPE: 6,08%.
- RMSE: 97,37 triệu VNĐ.
- R²: 98,85%.

**Kịch bản hãng–dòng chưa gặp:**

- 3.219 mẫu test.
- MAE: 26,33 triệu VNĐ.
- MAPE: 5,92%.
- RMSE: 45,33 triệu VNĐ.
- R²: 99,60%.

**Lời thuyết trình gợi ý:**

“Kết quả ngẫu nhiên đạt MAE 8,72 triệu và R² 99,89%, nhưng đây là kịch bản dễ hơn vì train và test có thể chia sẻ nhiều đặc điểm phân bố. Nhóm chọn **phép chia theo thời gian** làm kết quả chính. Trên 4.173 xe năm 2026, MAE tăng lên 46,21 triệu, RMSE 97,37 triệu và MAPE 6,08%, trong khi R² vẫn đạt 98,85%. Điều này cho thấy model theo được xu hướng lớn của dải giá, nhưng sai số tuyệt đối ở một số xe vẫn có thể cao.

Ở kịch bản giữ riêng hãng–dòng chưa gặp, MAE là 26,33 triệu và MAPE 5,92%. Sự khác biệt giữa ba kịch bản chứng minh cách chia tập ảnh hưởng rất lớn đến cách hiểu hiệu quả model. Ngoài ra, vì toàn bộ nhãn giá là giá ước lượng, các chỉ số trên chưa phải bằng chứng xác nhận độ chính xác với giao dịch thật.”

**Giải thích ngắn các chỉ số nếu cần:**

- MAE: sai lệch tuyệt đối trung bình, dễ diễn giải theo triệu VNĐ.
- RMSE: phạt mạnh hơn các trường hợp sai số lớn.
- MAPE: sai số trung bình theo phần trăm.
- R²: tỷ lệ biến thiên của giá được model giải thích trên tập đánh giá.

**Lý do không có scatter giá thật–dự đoán:** Artifact không lưu cặp `y_true/y_pred` của từng mẫu; nhóm không tự tạo số liệu giả.

**Câu chuyển:** “Các artifact và pipeline vừa trình bày đã được tích hợp thành website với ba nhóm giao diện chính.”

---

## Slide 15 — Giao diện 1/3: Trang chủ và tài khoản

**Thời lượng gợi ý:** 55–70 giây.

**Mục tiêu của slide:** Giới thiệu luồng sử dụng cơ bản từ truy cập website đến nhận kết quả và quản lý tài khoản.

**Ba ảnh trên slide:**

1. Trang chủ và kết quả định giá.
2. Đăng nhập.
3. Đăng ký.

**Các chức năng cần mô tả:**

- Form nhập thông tin xe.
- Giá dự đoán, giá gốc, khoảng ±5%, khấu hao và độ tin cậy.
- Ước tính tổng chi phí sở hữu — TCO.
- Đăng ký, đăng nhập và lưu dữ liệu theo tài khoản.

**Lời thuyết trình gợi ý:**

“Trang chủ là giao diện trung tâm của hệ thống. Người dùng chọn hãng, dòng, năm sản xuất, số kilomet cùng các thông tin liên quan rồi bấm dự đoán. Kết quả được hiển thị ngay bên dưới, gồm giá dự đoán, giá gốc tham chiếu, tỷ lệ khấu hao, khoảng giá và độ tin cậy. Trang chủ còn có phần ước tính tổng chi phí sở hữu trong một khoảng thời gian dự kiến, bao gồm khấu hao, nhiên liệu hoặc điện và bảo dưỡng.

Người dùng chưa có tài khoản vẫn có thể tham khảo giá, nhưng chức năng đăng ký và đăng nhập giúp hệ thống gắn lịch sử dự đoán, tin đăng và đánh giá với đúng người dùng. Các biểu mẫu xác thực được thiết kế ngắn gọn, tập trung vào thao tác chính.”

**Điểm cần nhấn mạnh:** TCO là ước tính theo tham số đầu vào và quy tắc trong hệ thống, không phải hóa đơn chi phí thực tế.

**Câu chuyển:** “Sau khi tham khảo giá, người dùng có thể tìm xe trên marketplace hoặc đặt hai xe cạnh nhau để so sánh.”

---

## Slide 16 — Giao diện 2/3: Marketplace và so sánh xe

**Thời lượng gợi ý:** 65–80 giây.

**Mục tiêu của slide:** Cho thấy model không đứng độc lập mà được tích hợp vào quy trình tham khảo mua bán xe.

**Ba ảnh trên slide:**

1. Sàn xe.
2. Chi tiết tin đăng.
3. So sánh hai xe.

**Các chức năng cần mô tả:**

- Tìm kiếm theo tiêu đề, hãng, dòng hoặc khu vực; lọc theo hãng.
- Hiển thị giá rao và giá AI gợi ý trên mỗi tin.
- Trang chi tiết có ảnh, thông số, người bán, liên hệ, chênh lệch giá và mặt bằng thị trường.
- Chủ tin có thể sửa hoặc xóa tin của mình.
- Người dùng có thể đánh giá bằng số sao và nội dung nhận xét.
- So sánh hai xe theo giá dự đoán, giá gốc, khấu hao, khoảng giá, độ tin cậy và dữ liệu thị trường nếu có.

**Lời thuyết trình gợi ý:**

“Marketplace hiển thị các xe đang bán cùng hai mức giá: giá người bán đưa ra và giá AI gợi ý. Người dùng có thể tìm theo hãng, dòng, tiêu đề hoặc khu vực. Khi mở một tin, hệ thống trình bày thông số xe, thông tin người bán, mức chênh lệch giữa giá rao và giá AI, đồng thời tổng hợp mặt bằng giá từ các tin phù hợp nếu cơ sở dữ liệu có dữ liệu gần đây.

Chức năng so sánh sử dụng cùng pipeline để định giá hai xe trong một request. Kết quả được đặt cạnh nhau để người dùng đối chiếu giá dự đoán, khấu hao, độ tin cậy và giá thị trường. Hệ thống chỉ kết luận dựa trên dữ liệu đang có, không tự khẳng định một chiếc xe tốt hơn về chất lượng vật lý.”

**Điểm cần nhấn mạnh:** Giá marketplace là dữ liệu tham khảo từ tin đăng; không đồng nghĩa giá giao dịch cuối cùng.

**Câu chuyển:** “Nhóm giao diện tiếp theo hỗ trợ theo dõi dữ liệu sử dụng và quan sát hoạt động nội bộ của mô hình.”

---

## Slide 17 — Giao diện 3/3: Phân tích và quản trị

**Thời lượng gợi ý:** 65–80 giây.

**Mục tiêu của slide:** Trình bày chức năng thống kê, lịch sử cá nhân và trang giải thích model cho ADMIN.

**Ba ảnh trên slide:**

1. Thống kê tổng quan.
2. Lịch sử dự đoán.
3. Mô hình AI dành cho ADMIN.

**Các chức năng cần mô tả:**

- Thống kê tổng lượt dự đoán, top hãng, top dòng, phân bố tình trạng và nhiên liệu.
- Hiển thị metrics của pipeline Extra Trees trên trang thống kê.
- Lịch sử cá nhân giới hạn 50 dự đoán gần nhất của tài khoản đang đăng nhập.
- Trang ADMIN mô phỏng sáu mốc vòng đời.
- Backend chọn 16 filter CNN nổi bật trong 32 filter và 16 unit LSTM nổi bật trong 48 unit.
- Endpoint trang và endpoint dữ liệu đều kiểm tra quyền `is_staff`.

**Lời thuyết trình gợi ý:**

“Trang thống kê tổng hợp hành vi sử dụng hệ thống, ví dụ hãng và dòng xe được tra nhiều nhất, phân bố tình trạng và nhiên liệu. Lịch sử chỉ truy vấn dữ liệu của người dùng hiện tại, giúp bảo đảm mỗi tài khoản xem đúng các lần dự đoán của mình.

Trang **Mô hình AI** dành riêng cho tài khoản có quyền staff. Backend đọc activation thật của tầng `cnn_conv_2`; với LSTM, hệ thống tạo một lớp probe có `return_sequences=True` và sao chép đúng trọng số để quan sát trạng thái ẩn tại cả sáu bước. Giao diện chỉ chọn 16 filter hoặc unit có activation nổi bật để biểu đồ dễ đọc. Màu đậm thể hiện activation có độ lớn cao; không được hiểu trực tiếp là giá chắc chắn tăng hoặc giảm.”

**Điểm cần nhấn mạnh:** Đây là trực quan hóa biểu diễn nội bộ, chưa phải phương pháp giải thích nhân quả như SHAP.

**Câu chuyển:** “Từ toàn bộ quy trình và sản phẩm, nhóm tổng hợp các ưu điểm và hạn chế chính.”

---

## Slide 18 — Quy trình sử dụng, ưu điểm và hạn chế

**Thời lượng gợi ý:** 70–85 giây.

**Mục tiêu của slide:** Đánh giá sản phẩm cân bằng, thể hiện nhóm hiểu cả giá trị và ranh giới của hệ thống.

**Luồng người dùng trên slide:**

`Nhập thông tin → kiểm tra dữ liệu → tạo đặc trưng → Extra Trees suy luận → hiển thị và lưu kết quả`

**Ưu điểm:**

- Dự đoán nhanh và giao diện nhất quán.
- Pipeline đánh giá bằng ba kịch bản.
- Tích hợp so sánh, marketplace, lịch sử, thống kê và độ tin cậy.
- Artifact được lưu để tái sử dụng khi server khởi động.

**Hạn chế:**

- Toàn bộ nhãn giá hiện là giá ước lượng.
- Chưa phản ánh đầy đủ nội thất, ngoại thất, tai nạn và bảo dưỡng.
- Chuỗi CNN–LSTM được tái tạo, chưa phải lịch sử thật.
- Extra Trees khó ngoại suy khi gặp vùng dữ liệu hoặc xu hướng thị trường hoàn toàn mới.
- Độ tin cậy chưa phải xác suất được hiệu chỉnh.

**Lời thuyết trình gợi ý:**

“Về trải nghiệm, người dùng chỉ cần nhập thông tin, còn các bước kiểm tra, tạo đặc trưng, suy luận và lưu lịch sử được hệ thống tự động thực hiện. Sản phẩm có ưu điểm là tốc độ phản hồi nhanh, giao diện thống nhất và tích hợp nhiều chức năng thay vì chỉ có một form dự đoán. Về phương pháp, model được đánh giá bằng ba kịch bản giúp nhìn kết quả thực tế hơn.

Tuy nhiên, giới hạn lớn nhất vẫn là chất lượng nhãn. Khi toàn bộ giá đều là giá ước lượng, model có thể học rất tốt quy tắc tạo dữ liệu mà chưa chắc phản ánh đầy đủ giao dịch ngoài thị trường. Ngoài ra, dữ liệu chưa mô tả tình trạng vật lý và chuỗi CNN–LSTM chưa phải lịch sử thật. Vì vậy hệ thống phù hợp nhất với vai trò hỗ trợ tham khảo.”

**Điểm cần nhấn mạnh:** Ưu điểm và hạn chế phải được trình bày cân bằng, không phòng thủ hoặc né tránh giới hạn dữ liệu.

**Câu chuyển:** “Từ các hạn chế đã xác định, nhóm đề xuất năm hướng phát triển ưu tiên.”

---

## Slide 19 — Hướng phát triển

**Thời lượng gợi ý:** 60–75 giây.

**Mục tiêu của slide:** Đề xuất lộ trình phát triển có thứ tự ưu tiên, bắt đầu từ dữ liệu thay vì chỉ tăng độ phức tạp model.

**Năm hướng trên slide:**

1. **Dữ liệu thật:** thu thập giá giao dịch có nguồn, thời điểm và khu vực rõ ràng.
2. **Đánh giá bền vững:** tập kiểm thử độc lập, backtest theo thời gian và theo dõi data drift.
3. **Ảnh và tình trạng:** bổ sung nội thất, ngoại thất, tai nạn, bảo dưỡng; chỉ dùng computer vision khi có ảnh gắn nhãn phù hợp.
4. **Triển khai:** API dự đoán, cơ sở dữ liệu production, bảo mật và giám sát model.
5. **Thị trường:** mở rộng thu thập dữ liệu hợp pháp và cập nhật mặt bằng giá theo thời gian.

**Lời thuyết trình gợi ý:**

“Hướng ưu tiên đầu tiên không phải thêm một mô hình phức tạp hơn, mà là thu thập **giá giao dịch thật** có nguồn và thời gian rõ ràng. Khi có nhãn đáng tin cậy, nhóm có thể tạo tập kiểm thử độc lập, backtest theo thời gian và theo dõi sự thay đổi phân bố dữ liệu sau triển khai.

Tiếp theo, hệ thống có thể bổ sung dữ liệu nội thất, ngoại thất, tai nạn và bảo dưỡng. Computer vision chỉ nên triển khai khi có tập ảnh được gắn nhãn đúng mục tiêu. Về hạ tầng, cần xây dựng API, chuyển sang cơ sở dữ liệu production, tắt cấu hình debug và bổ sung giám sát model. Cuối cùng, dữ liệu marketplace cần được cập nhật thường xuyên và thu thập theo quy định của nguồn.”

**Điểm cần nhấn mạnh:** Thứ tự hợp lý là dữ liệu → đánh giá → đặc trưng/model → triển khai.

**Câu chuyển:** “Từ toàn bộ quá trình nghiên cứu và xây dựng, nhóm xin tổng kết những kết quả chính của đề tài.”

---

## Slide 20 — Kết luận và cảm ơn

**Thời lượng gợi ý:** 40–55 giây.

**Mục tiêu của slide:** Tóm tắt giá trị đạt được, kết thúc dứt khoát và mời hội đồng đặt câu hỏi.

**Nội dung xuất hiện trên slide:**

- Hoàn thiện pipeline Extra Trees và đánh giá đa kịch bản.
- Tích hợp thành website Django có dự đoán, so sánh, marketplace, thống kê và lịch sử.
- Duy trì CNN–LSTM cho mục tiêu nghiên cứu, trực quan hóa và dự phòng.
- Lời cảm ơn và Q&A.

**Lời thuyết trình gợi ý:**

“Qua đề tài, nhóm đã xây dựng được một quy trình tương đối đầy đủ từ chuẩn bị dữ liệu, tạo đặc trưng, huấn luyện và đánh giá model đến tích hợp thành website. **Extra Trees kết hợp TargetEncoder** là pipeline dự đoán chính; **CNN 1D kết hợp LSTM** được duy trì cho mục tiêu nghiên cứu và trực quan hóa. Website đã cung cấp các chức năng dự đoán, so sánh, marketplace, lịch sử, thống kê và quản trị.

Kết quả cho thấy khả năng tích hợp AI vào một bài toán thực tế, đồng thời nhóm cũng xác định rõ giới hạn của dữ liệu ước lượng và hướng cải thiện trong tương lai. Nhóm xin chân thành cảm ơn thầy/cô và các bạn đã lắng nghe. Nhóm sẵn sàng tiếp nhận câu hỏi và trao đổi.”

**Cách kết thúc:** Dừng một nhịp sau câu cảm ơn, nhìn về phía hội đồng và mời đặt câu hỏi. Không tiếp tục giải thích thêm khi chưa có câu hỏi.

---

# Phần ghi nhớ nhanh khi trả lời phản biện

## 1. Mô hình nào đang dự đoán giá chính?

“Trong `do_predict`, hệ thống kiểm tra `PRICE_MODEL_LOADED` trước. Khi `car_extra_trees.pkl` nạp thành công, Extra Trees tạo giá dự đoán. CNN–LSTM chỉ được gọi ở nhánh dự phòng và phục vụ trang activation dành cho ADMIN.”

## 2. Tại sao R² cao nhưng MAE theo thời gian vẫn là 46,21 triệu?

“R² đo mức model giải thích biến thiên trên toàn dải giá, trong khi MAE đo sai lệch trung bình theo đơn vị triệu đồng. Dataset có dải giá từ khoảng 41,72 đến 3.424,39 triệu, nên model có thể theo đúng xu hướng lớn và vẫn có sai số tuyệt đối đáng kể.”

## 3. CNN có xử lý ảnh xe không?

“Không. Project dùng Conv1D trên chuỗi sáu giai đoạn vòng đời. Ảnh tin đăng chỉ được lưu và hiển thị; chưa được đưa vào model định giá.”

## 4. LSTM có học lịch sử thật của cùng một chiếc xe không?

“Chưa. Chuỗi được tái tạo từ snapshot hiện tại bằng cách tăng dần tuổi, số km và số chủ theo sáu mốc. Đây là giới hạn đã được nhóm ghi rõ.”

## 5. Dataset có phải giá giao dịch thật không?

“Chưa. Trường `nguon_gia` của cả 16.845 dòng hiện là `gia_uoc_luong`. Vì vậy các metrics phản ánh dataset hiện tại và kết quả chỉ nên dùng để tham khảo.”

## 6. Độ tin cậy có nghĩa là gì?

“Đó là chỉ số ổn định được tính từ độ phân tán dự đoán giữa 150 cây kết hợp với MAE test. Chỉ số này không phải xác suất đã được hiệu chỉnh và không bảo đảm giá giao dịch.”

## 7. Vì sao chọn kết quả theo thời gian làm kết quả chính?

“Phép chia theo thời gian giữ xe năm 2026 làm tập test và gần với tình huống dự đoán dữ liệu mới hơn. Nó thận trọng và thực tế hơn phép chia ngẫu nhiên trong project hiện tại.”

# Các thông tin không được tự bổ sung khi thuyết trình

- Không khẳng định hệ điều hành hoặc IDE cụ thể vì source không khai báo.
- Không gọi dataset là dữ liệu giao dịch thật.
- Không nói CNN xử lý ảnh xe.
- Không nói LSTM học lịch sử thật của cùng một xe.
- Không gọi độ tin cậy là xác suất xe sẽ bán đúng giá.
- Không tạo hoặc đọc thêm MSE, scatter `y_true/y_pred` vì artifact không lưu dữ liệu cần thiết.
- Không khẳng định model đã sẵn sàng triển khai production trên toàn thị trường.
