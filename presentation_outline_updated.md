# KỊCH BẢN CẬP NHẬT — VALUDRIVE AI FINAL PROFESSIONAL

Tài liệu này đi kèm `Du_Doan_Gia_Xe_Cu_AI_Final_Professional.pptx`. Slide 1–12 được giữ nguyên và tiếp tục sử dụng nội dung thuyết trình trong `presentation_outline.md`. Phần dưới đây thay thế hoàn toàn kịch bản slide 13–20, tập trung vào thuật ngữ chuyên ngành, cách giải thích dễ nói và các câu hỏi hội đồng có thể đặt ra.

---

## Slide 13 — Hệ thống mô hình AI

### Mục tiêu của slide

Giới thiệu AI stack ở mức tổng quan, phân biệt rõ ba bài toán, ba loại dữ liệu và chức năng website tương ứng.

### Ý chính

ValuDrive AI không sử dụng một mô hình duy nhất cho mọi chức năng. Hệ thống tổ chức theo kiến trúc multi-model, trong đó mỗi mô hình chịu trách nhiệm cho một dạng dữ liệu và một đầu ra riêng.

### Lời thuyết trình

Phần trọng tâm của hệ thống gồm ba nhóm mô hình tương ứng với ba loại bài toán. Price Regression sử dụng Extra Trees Regressor và Target Encoding để dự đoán giá từ thuộc tính xe dạng bảng; kết quả phục vụ trang chủ, so sánh và gợi ý giá trên sàn xe. Text Classification sử dụng TF-IDF character n-gram cùng Logistic Regression để phân loại nhận xét trên trang chi tiết tin. Sequence Modeling sử dụng CNN1D và LSTM trên chuỗi vòng đời mô phỏng. Cách tổ chức multi-model giúp mỗi dạng dữ liệu được xử lý bằng kiến trúc phù hợp, thay vì bắt một mô hình duy nhất xử lý đồng thời dữ liệu bảng, văn bản và chuỗi. Ba nhóm mô hình bổ sung cho nhau nhưng không thay thế vai trò của nhau.

### Giải thích thuật ngữ

- **Price Regression:** dự đoán một giá trị liên tục, trong đồ án là giá xe tham khảo.
- **Text Classification:** gán văn bản vào một trong các nhãn đã định nghĩa.
- **Sequence Modeling:** học quan hệ giữa các trạng thái được sắp xếp theo thứ tự.
- **Multi-model Architecture:** nhiều mô hình chuyên biệt cùng hoạt động trong một hệ thống.

### Câu chuyển tiếp

“Để ba nhóm mô hình nhận đúng dữ liệu, hệ thống cần một pipeline tiền xử lý riêng cho từng dạng đầu vào.”

### Câu hỏi có thể gặp

Vì sao không dùng CNN1D–LSTM làm mô hình duy nhất cho cả giá xe và nhận xét?

### Trả lời đề xuất

Dữ liệu giá là dữ liệu bảng, nhận xét là văn bản, còn CNN1D–LSTM nhận tensor tuần tự. Ba dạng dữ liệu có cấu trúc và mục tiêu khác nhau; sử dụng mô hình chuyên biệt giúp pipeline rõ ràng, dễ đánh giá và phù hợp hơn với từng bài toán.

---

## Slide 14 — Pipeline tiền xử lý dữ liệu

### Mục tiêu của slide

Trình bày ba giai đoạn chung của quá trình chuẩn bị dữ liệu mà không liệt kê chi tiết kỹ thuật thành nhiều bước nhỏ.

### Ý chính

Ba loại dữ liệu đi qua những phép biến đổi khác nhau, nhưng cách biến đổi ở lúc huấn luyện và lúc website suy luận phải hoàn toàn nhất quán.

### Lời thuyết trình

Pipeline tiền xử lý được chia thành ba giai đoạn lớn. Data Intake tiếp nhận thuộc tính xe, nhận xét người dùng và chuỗi vòng đời. Feature Pipeline kiểm tra tính hợp lệ, làm sạch, tạo đặc trưng rồi mã hóa hoặc chuẩn hóa theo từng loại dữ liệu. Model-ready Data là đầu ra đã sẵn sàng: bảng đặc trưng cho mô hình giá, vector thưa cho mô hình văn bản và tensor tuần tự cho mô hình CNN1D–LSTM. Điểm cần nhấn mạnh là mỗi nhánh có phép biến đổi riêng, nhưng toàn bộ phép biến đổi phải được tái sử dụng nhất quán giữa huấn luyện và suy luận trên website. Nếu cách mã hóa lúc vận hành khác lúc huấn luyện, ý nghĩa của đầu vào sẽ thay đổi và dự đoán không còn đáng tin cậy.

### Giải thích thuật ngữ

- **Data Intake:** tiếp nhận dữ liệu thô từ tệp hoặc người dùng.
- **Data Validation:** kiểm tra kiểu, miền giá trị và tính hợp lệ.
- **Feature Engineering:** tạo đặc trưng mới có ích cho mô hình.
- **Encoding & Scaling:** chuyển dữ liệu chữ thành số và đưa đặc trưng số về thang phù hợp.
- **Sparse Text Vector:** vector có phần lớn phần tử bằng không, thường dùng cho TF-IDF.
- **Sequential Tensor:** mảng nhiều chiều lưu các trạng thái theo thứ tự.

### Câu chuyển tiếp

“Sau khi dữ liệu dạng bảng đã sẵn sàng, pipeline đầu tiên được sử dụng để dự đoán giá xe.”

### Câu hỏi có thể gặp

Tại sao không áp dụng cùng một phép tiền xử lý cho cả ba mô hình?

### Trả lời đề xuất

Target Encoding phù hợp với biến phân loại dạng bảng, TF-IDF được thiết kế cho văn bản, còn CNN1D–LSTM yêu cầu tensor đã chuẩn hóa. Dùng chung một phép biến đổi sẽ làm mất cấu trúc đặc trưng của từng loại dữ liệu.

---

## Slide 15 — Price Regression Pipeline

### Mục tiêu của slide

Mô tả trực quan đường đi từ đặc trưng xe đến giá dự đoán và làm rõ vai trò của Target Encoding cùng Extra Trees Ensemble.

### Ý chính

Mô hình giá kết hợp mã hóa đặc trưng phân loại với ensemble learning để học quan hệ phi tuyến và phục vụ suy luận có độ trễ thấp.

### Lời thuyết trình

Price Regression Pipeline bắt đầu từ các đặc trưng xe như hãng, dòng, năm sản xuất và quãng đường. Target Encoding chuyển đặc trưng phân loại thành giá trị số có liên hệ với mục tiêu dự đoán mà không tạo thứ tự giả giữa các nhãn. Extra Trees là một mô hình ensemble gồm nhiều cây quyết định ngẫu nhiên hóa; kết quả cuối được tổng hợp từ các cây để học quan hệ phi tuyến và giảm dao động. Pipeline dự đoán tỷ lệ giá trị còn lại rồi quy đổi thành giá theo triệu đồng. Đây là mô hình định giá chính của website vì phù hợp với dữ liệu bảng chứa cả biến chữ và biến số, đồng thời có tốc độ suy luận đủ nhanh cho trang chủ, so sánh hai xe và gợi ý giá tin đăng.

### Giải thích thuật ngữ

- **Target Encoding:** mã hóa mỗi nhóm phân loại bằng thống kê liên quan đến biến mục tiêu.
- **Ensemble Learning:** tổng hợp nhiều mô hình thành một kết quả chung.
- **Randomized Decision Trees:** cây quyết định có ngưỡng chia được ngẫu nhiên hóa để tăng tính đa dạng.
- **Non-linear Regression:** học quan hệ không bị giới hạn ở một đường tuyến tính.
- **Low-latency Inference:** trả dự đoán trong thời gian ngắn khi website nhận yêu cầu.

### Câu chuyển tiếp

“Mô hình tiếp theo không xử lý thuộc tính xe mà chuyển một nhận xét tiếng Việt thành nhãn cảm xúc.”

### Câu hỏi có thể gặp

Target Encoding có tạo ra nguy cơ rò rỉ thông tin từ biến mục tiêu không?

### Trả lời đề xuất

Có nguy cơ nếu mã hóa toàn bộ dữ liệu trước khi chia tập. Trong đồ án, encoder được đặt trong pipeline học máy và được fit trên phần dữ liệu huấn luyện, nhờ đó hạn chế việc mẫu kiểm tra ảnh hưởng đến phép mã hóa.

### Nguồn số liệu và kiến trúc

`predictor/train_extra_trees.py`, `predictor/model_metrics.json` và artifact `predictor/car_extra_trees.pkl`.

---

## Slide 16 — Text Classification Pipeline

### Mục tiêu của slide

Minh họa trực quan một nhận xét đi qua character n-gram, TF-IDF, bộ phân loại tuyến tính và trở thành nhãn cảm xúc.

### Ý chính

Mô hình sử dụng đặc trưng ký tự và vector thưa để phân loại nhận xét tiếng Việt trong phạm vi tập dữ liệu demo.

### Lời thuyết trình

Text Classification Pipeline minh họa một nhận xét đi qua bốn lớp xử lý. Character n-gram tạo đặc trưng từ các cụm ký tự ngắn, nhờ đó mô hình bền hơn trước lỗi chính tả và biến thể cách viết. TF-IDF Weighting chuyển các cụm ký tự thành vector thưa, tăng trọng số tín hiệu có khả năng phân biệt và giảm trọng số tín hiệu quá phổ biến. Logistic Regression là bộ phân loại tuyến tính trả xác suất cho hai nhãn cảm xúc. Trên tập holdout gồm hai mươi nhận xét tiếng Việt, độ chính xác đạt bảy mươi lăm phần trăm. Đây là kết quả thử nghiệm trong phạm vi tập dữ liệu nhỏ, vì vậy mô hình phù hợp để minh họa chức năng phân loại đánh giá nhưng chưa đại diện cho mọi cách diễn đạt của người dùng thực tế.

### Giải thích thuật ngữ

- **Character n-gram:** chuỗi con gồm một số ký tự liên tiếp.
- **TF-IDF Weighting:** đánh trọng số cao cho tín hiệu phân biệt và thấp cho tín hiệu quá phổ biến.
- **Sparse Vector:** biểu diễn số có phần lớn giá trị bằng không.
- **Linear Classifier:** phân lớp dựa trên tổ hợp tuyến tính của đặc trưng.
- **Sentiment Label:** nhãn thể hiện sắc thái tích cực hoặc tiêu cực.

### Câu chuyển tiếp

“Từ dữ liệu văn bản, phần tiếp theo chuyển sang kiến trúc học sâu dành cho chuỗi vòng đời xe.”

### Câu hỏi có thể gặp

Vì sao thuật toán tên Logistic Regression nhưng lại dùng cho phân loại?

### Trả lời đề xuất

Thuật toán mô hình hóa xác suất của lớp bằng hàm logistic. Trong đồ án, đầu ra được dùng để chọn giữa hai nhãn cảm xúc, nên đây là bài toán phân loại nhị phân chứ không dự đoán một giá trị liên tục.

### Nguồn số liệu

Accuracy 75% và 20 mẫu holdout được đọc từ `predictor/sentiment_metrics.json`; cấu hình pipeline nằm trong `predictor/train_sentiment.py`.

---

## Slide 17 — CNN1D–LSTM Sequence Model

### Mục tiêu của slide

Trình bày đúng model graph đã xác minh từ source code, gồm ba nhánh song song trước bước Concatenate.

### Ý chính

CNN1D trích xuất mẫu cục bộ, LSTM mô hình hóa phụ thuộc theo thứ tự, còn skip connection giữ trạng thái xe gần nhất; ba vector được hợp nhất trước đầu ra.

### Lời thuyết trình

Source code xác nhận đây là kiến trúc song song. Tensor vòng đời gồm sáu trạng thái, mỗi trạng thái có mười bốn đặc trưng. Nhánh CNN1D nhận tensor đã bổ sung nhiễu trong lúc huấn luyện, trích xuất mẫu cục bộ rồi tổng hợp feature maps. Nhánh LSTM đọc cùng tensor để mô hình hóa phụ thuộc theo thứ tự. Một skip connection lấy trạng thái xe gần nhất từ đầu vào sạch. Ba vector được Concatenate trước các lớp suy luận và đầu ra tỷ lệ giá. Activation Map ở cuối slide là ảnh runtime thật từ trang quản trị; nó minh họa phản ứng trung gian của mô hình chuỗi, không phải bằng chứng giải thích trực tiếp kết quả Extra Trees. Vì vậy slide chỉ mô tả đúng chức năng được source code xác nhận.

### Giải thích thuật ngữ

- **Local Pattern Extraction:** phát hiện mẫu ngắn giữa những bước gần nhau bằng CNN1D.
- **Temporal Dependency Modeling:** ghi nhớ quan hệ theo thứ tự của toàn chuỗi bằng LSTM.
- **Skip Connection:** đưa trực tiếp một phần đầu vào đến bước hợp nhất.
- **Concatenate:** ghép các vector đặc trưng theo chiều cuối.
- **Sequence-level Prediction:** tạo một đầu ra chung cho toàn chuỗi.
- **Activation Map:** bản đồ cường độ phản ứng của các đơn vị trung gian.

### Câu chuyển tiếp

“Sau khi mô hình được huấn luyện và đánh giá, các artifact cần được đưa vào quy trình phục vụ website.”

### Câu hỏi có thể gặp

CNN1D và LSTM trong source code chạy tuần tự hay song song?

### Trả lời đề xuất

Chúng chạy song song trên cùng tensor đã bổ sung nhiễu. Nhánh CNN1D, nhánh LSTM và vector trạng thái gần nhất được ghép bằng Concatenate, sau đó mới đi qua các lớp suy luận để tạo đầu ra.

### Nguồn kiến trúc

`predictor/train_model.py` phần xây dựng model, `predictor/neural_features.py`, `predictor/views.py` phần model visualization và ảnh runtime `presentation_assets_updated/mohinhAI.png`.

---

## Slide 18 — Model Lifecycle

### Mục tiêu của slide

Phân biệt rõ Offline Training và Online Inference, đồng thời giải thích vai trò của model artifacts trong triển khai.

### Ý chính

Mô hình được huấn luyện một lần trước khi triển khai; website chỉ nạp artifact và thực hiện suy luận cho nhiều yêu cầu.

### Lời thuyết trình

Model Lifecycle tách rõ hai giai đoạn. Offline Training diễn ra trước khi triển khai, gồm chuẩn bị dữ liệu, huấn luyện, đánh giá và lưu model artifacts. Artifacts bao gồm mô hình cùng các bộ tiền xử lý cần thiết. Online Inference bắt đầu khi người dùng nhập thông tin trên website; hệ thống áp dụng lại phép biến đổi, gọi model serving và trả prediction response. Website không huấn luyện lại mô hình cho từng request, vì việc đó vừa chậm vừa tạo kết quả không ổn định. Thông điệp “Train once — Serve many requests” tóm tắt cách hệ thống đạt độ trễ thấp trong kiến trúc client–server. Việc lưu cả mô hình lẫn preprocessor còn bảo đảm dữ liệu runtime có cùng ý nghĩa với dữ liệu huấn luyện.

### Giải thích thuật ngữ

- **Offline Training:** huấn luyện tách khỏi luồng yêu cầu người dùng.
- **Model Artifact:** tệp lưu mô hình hoặc bộ tiền xử lý đã học.
- **Online Inference:** tạo dự đoán khi hệ thống đang phục vụ.
- **Model Serving:** lớp ứng dụng nạp mô hình và cung cấp kết quả.
- **Prediction Response:** dữ liệu dự đoán trả về phía giao diện.

### Câu chuyển tiếp

“Hiệu quả của các pipeline được tổng hợp trên dashboard đánh giá ở slide tiếp theo.”

### Câu hỏi có thể gặp

Vì sao website không huấn luyện lại mô hình sau mỗi yêu cầu?

### Trả lời đề xuất

Huấn luyện cần nhiều thời gian và tài nguyên, trong khi suy luận chỉ cần artifact đã học. Tách hai giai đoạn giúp phản hồi nhanh, tái lập kết quả và kiểm soát phiên bản mô hình.

---

## Slide 19 — Model Performance

### Mục tiêu của slide

Trình bày các chỉ số đã được xác minh, làm rõ tập đánh giá của từng mô hình và nêu giới hạn bằng các nhãn ngắn.

### Ý chính

Các chỉ số chỉ có ý nghĩa khi gắn với đúng cách chia dữ liệu; không so sánh trực tiếp temporal test với random test.

### Lời thuyết trình

Dashboard sử dụng đúng số liệu đã lưu trong các tệp đánh giá. Mô hình giá được báo cáo theo temporal test gồm 4.173 xe của năm 2026, với MAE 46,21 triệu đồng và R² 98,85%. Mô hình văn bản đạt Accuracy 75% trên 20 nhận xét holdout. Sequence Model có tập random test riêng gồm 1.710 mẫu, MAE 24,85 triệu và R² 99,65%, nên không so sánh trực tiếp với temporal test của Extra Trees. Ba nhãn cuối nhắc lại rủi ro sai lệch dữ liệu, thiếu thông tin tình trạng thực và khả năng tổng quát hóa. Đặc biệt, toàn bộ nhãn giá trong dataset hiện tại là giá ước lượng, vì vậy kết quả cần được xem là bằng chứng kỹ thuật trong phạm vi dữ liệu đồ án.

### Giải thích thuật ngữ

- **MAE:** sai lệch tuyệt đối trung bình giữa dự đoán và nhãn giá.
- **R² Score:** mức độ mô hình giải thích biến thiên của dữ liệu trong tập đánh giá.
- **Accuracy:** tỷ lệ mẫu văn bản được phân loại đúng.
- **Temporal Test:** huấn luyện trên giai đoạn trước và kiểm tra trên thời điểm mới hơn.
- **Generalization Risk:** nguy cơ chất lượng giảm trên dữ liệu khác phân bố huấn luyện.

### Câu chuyển tiếp

“Từ kiến trúc và kết quả đánh giá, nhóm tổng kết ba đóng góp chính của đồ án.”

### Câu hỏi có thể gặp

Vì sao R² cao nhưng MAE vẫn hơn 46 triệu đồng?

### Trả lời đề xuất

R² đo khả năng giải thích biến thiên tương đối của toàn bộ dải giá, còn MAE đo sai lệch tuyệt đối bằng tiền. Dataset có nhiều phân khúc giá rất rộng nên R² có thể cao trong khi sai lệch tiền tệ vẫn đáng kể.

### Nguồn số liệu

- Price Regression: `predictor/model_metrics.json`, mục temporal evaluation.
- Text Classification: `predictor/sentiment_metrics.json`.
- Sequence Model: `predictor/neural_model_metrics.json`.

---

## Slide 20 — Kết quả đạt được

### Mục tiêu của slide

Khép lại bài thuyết trình bằng ba đóng góp cấp hệ thống và mời hội đồng trao đổi.

### Ý chính

Đồ án tích hợp nhiều mô hình vào website, phân công đúng bài toán và phục vụ dự đoán trực tiếp theo kiến trúc client–server.

### Lời thuyết trình

Đồ án đạt ba kết quả chính. Thứ nhất, Integrated AI Pipeline kết nối giao diện, hệ thống xử lý, cơ sở dữ liệu và mô hình thành một sản phẩm thống nhất. Thứ hai, Multi-model Architecture phân công đúng mô hình cho hồi quy giá, phân loại văn bản và xử lý chuỗi. Thứ ba, Real-time Inference cho phép người dùng nhận kết quả trực tiếp trên website mà không phải chờ huấn luyện lại. Những kết quả này chứng minh mô hình đã được tích hợp vào quy trình sử dụng thực tế thay vì chỉ dừng ở notebook hoặc script thử nghiệm. Hướng phát triển tiếp theo là bổ sung giao dịch thật, dữ liệu tình trạng kỹ thuật và cơ chế giám sát chất lượng theo thời gian. Nhóm xin cảm ơn thầy cô và các bạn đã lắng nghe.

### Giải thích thuật ngữ

- **Integrated AI Pipeline:** chuỗi xử lý thống nhất từ đầu vào đến kết quả AI.
- **Multi-model Architecture:** nhiều mô hình chuyên biệt cùng phục vụ một sản phẩm.
- **Real-time Inference:** trả kết quả trong thời gian tương tác của người dùng.
- **Client–Server Architecture:** giao diện gửi yêu cầu, máy chủ xử lý và trả phản hồi.

### Câu chuyển tiếp

“Phần trình bày của nhóm đến đây là kết thúc. Nhóm xin mời thầy cô đặt câu hỏi.”

### Câu hỏi có thể gặp

Nếu tiếp tục phát triển, nhóm ưu tiên cải tiến thành phần nào trước?

### Trả lời đề xuất

Ưu tiên cao nhất là dữ liệu giao dịch thực có mốc thời gian và tình trạng kỹ thuật. Dữ liệu tốt hơn giúp đánh giá temporal đáng tin cậy, giảm dataset bias và tạo nền tảng cho việc giải thích mô hình.
