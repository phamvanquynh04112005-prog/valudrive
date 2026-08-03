import hashlib
import json
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

from django.core.management.base import BaseCommand, CommandError

from predictor.models import GiaThiTruong


USER_AGENT = 'ValuDriveAcademicBot/1.0 (+market research; respectful single-page fetch)'


# Thu thập nội dung các thẻ script JSON-LD từ trang HTML công khai.
class JsonLdParser(HTMLParser):
    # Khởi tạo danh sách kết quả và trạng thái bộ đệm của trình phân tích.
    def __init__(self):
        super().__init__()
        self.blocks = []
        self._capturing = False
        self._buffer = []

    # Bắt đầu ghi dữ liệu khi gặp thẻ script có kiểu application/ld+json.
    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag.lower() == 'script' and attributes.get('type', '').lower() == 'application/ld+json':
            self._capturing = True
            self._buffer = []

    # Nối từng đoạn văn bản khi trình phân tích đang ở trong thẻ JSON-LD.
    def handle_data(self, data):
        if self._capturing:
            self._buffer.append(data)

    # Hoàn tất một khối JSON-LD khi gặp thẻ script đóng.
    def handle_endtag(self, tag):
        if tag.lower() == 'script' and self._capturing:
            self.blocks.append(''.join(self._buffer))
            self._capturing = False


# Duyệt đệ quy và phát ra mọi đối tượng từ cấu trúc JSON lồng nhau.
def walk_json(value):
    # Phát đối tượng hiện tại rồi tiếp tục duyệt toàn bộ giá trị con.
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from walk_json(child)
    # Duyệt lần lượt từng phần tử khi nút hiện tại là danh sách.
    elif isinstance(value, list):
        for child in value:
            yield from walk_json(child)


# Trích xuất các đề nghị có giá hợp lệ và loại bản ghi trùng từ JSON-LD.
def extract_offers(html, page_url):
    parser = JsonLdParser()
    parser.feed(html)
    offers = []
    seen = set()
    # Giải mã từng khối và bỏ qua JSON bị lỗi cấu trúc.
    for block in parser.blocks:
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            continue
        # Duyệt mọi nút để tìm giá nằm trực tiếp hoặc trong thuộc tính offers.
        for item in walk_json(data):
            offer = item.get('offers') if isinstance(item.get('offers'), dict) else item
            price = offer.get('price') or offer.get('lowPrice')
            # Bỏ qua đối tượng không công bố price hoặc lowPrice.
            if price is None:
                continue
            try:
                raw_price = float(str(price).replace(',', '').strip())
            except ValueError:
                continue
            # Chuẩn hóa giá về đơn vị triệu đồng khi nguồn dùng VND tuyệt đối.
            currency = str(offer.get('priceCurrency', 'VND')).upper()
            price_million = raw_price / 1_000_000 if currency == 'VND' or raw_price > 100_000 else raw_price
            item_url = item.get('url') or offer.get('url') or page_url
            item_url = urljoin(page_url, item_url)
            title = item.get('name') or offer.get('name') or ''
            identity = item.get('sku') or item.get('productID') or item_url
            identity = str(identity)
            # Chỉ giữ một đề nghị cho mỗi mã sản phẩm hoặc URL định danh.
            if identity in seen:
                continue
            seen.add(identity)
            offers.append({
                'id': identity,
                'url': item_url,
                'title': str(title)[:250],
                'price_million': price_million,
            })
    return offers


# Cung cấp lệnh Django thu thập một trang giá tuân thủ robots.txt.
class Command(BaseCommand):
    help = 'Thu thập giá từ một trang công khai có JSON-LD và lưu ảnh chụp thị trường.'

    # Khai báo nguồn, URL và thông tin xe bắt buộc từ dòng lệnh.
    def add_arguments(self, parser):
        parser.add_argument('--source', choices=['chotot', 'bonbanh', 'khac'], required=True)
        parser.add_argument('--url', required=True, help='URL công khai được phép thu thập')
        parser.add_argument('--brand', required=True)
        parser.add_argument('--model', required=True)
        parser.add_argument('--year', type=int)

    # Kiểm tra quyền truy cập, tải trang và cập nhật các mức giá tìm được.
    def handle(self, *args, **options):
        page_url = options['url']
        parsed = urlparse(page_url)
        # Chỉ chấp nhận địa chỉ web dùng giao thức HTTP hoặc HTTPS.
        if parsed.scheme not in ('http', 'https'):
            raise CommandError('Chỉ hỗ trợ URL HTTP/HTTPS.')

        robots_url = f'{parsed.scheme}://{parsed.netloc}/robots.txt'
        robots = RobotFileParser()
        robots.set_url(robots_url)
        # Đọc robots.txt và dừng nếu không thể xác nhận quyền thu thập.
        try:
            robots.read()
        except OSError as error:
            raise CommandError(f'Không đọc được robots.txt: {error}') from error
        # Từ chối tải trang nếu quy tắc của website không cho bot truy cập.
        if not robots.can_fetch(USER_AGENT, page_url):
            raise CommandError('robots.txt không cho phép thu thập URL này.')

        request = Request(page_url, headers={'User-Agent': USER_AGENT, 'Accept-Language': 'vi-VN,vi;q=0.9'})
        # Tải một trang duy nhất với user-agent minh bạch và thời gian chờ hữu hạn.
        try:
            with urlopen(request, timeout=20) as response:
                html = response.read().decode(response.headers.get_content_charset() or 'utf-8', errors='replace')
        except OSError as error:
            raise CommandError(f'Không tải được nguồn: {error}') from error

        offers = extract_offers(html, page_url)
        # Báo lỗi rõ ràng khi nguồn không cung cấp giá qua JSON-LD.
        if not offers:
            raise CommandError('Không tìm thấy giá JSON-LD. Nguồn có thể dùng JavaScript hoặc đã đổi cấu trúc.')

        updated = 0
        # Băm định danh nguồn rồi tạo mới hoặc cập nhật bản ghi thị trường tương ứng.
        for offer in offers:
            source_id = hashlib.sha256(offer['id'].encode('utf-8')).hexdigest()[:40]
            GiaThiTruong.objects.update_or_create(
                nguon=options['source'],
                ma_nguon=source_id,
                defaults={
                    'url_nguon': offer['url'],
                    'hang_xe': options['brand'],
                    'ten_xe': options['model'],
                    'nam_san_xuat': options['year'],
                    'gia_trieu': offer['price_million'],
                    'tieu_de': offer['title'],
                    'dang_hoat_dong': True,
                },
            )
            updated += 1
        self.stdout.write(self.style.SUCCESS(f'Đã cập nhật {updated} mức giá từ {page_url}'))
