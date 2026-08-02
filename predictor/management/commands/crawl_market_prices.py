import hashlib
import json
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

from django.core.management.base import BaseCommand, CommandError

from predictor.models import GiaThiTruong


USER_AGENT = 'ValuDriveAcademicBot/1.0 (+market research; respectful single-page fetch)'


class JsonLdParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks = []
        self._capturing = False
        self._buffer = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag.lower() == 'script' and attributes.get('type', '').lower() == 'application/ld+json':
            self._capturing = True
            self._buffer = []

    def handle_data(self, data):
        if self._capturing:
            self._buffer.append(data)

    def handle_endtag(self, tag):
        if tag.lower() == 'script' and self._capturing:
            self.blocks.append(''.join(self._buffer))
            self._capturing = False


def walk_json(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from walk_json(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk_json(child)


def extract_offers(html, page_url):
    parser = JsonLdParser()
    parser.feed(html)
    offers = []
    seen = set()
    for block in parser.blocks:
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            continue
        for item in walk_json(data):
            offer = item.get('offers') if isinstance(item.get('offers'), dict) else item
            price = offer.get('price') or offer.get('lowPrice')
            if price is None:
                continue
            try:
                raw_price = float(str(price).replace(',', '').strip())
            except ValueError:
                continue
            currency = str(offer.get('priceCurrency', 'VND')).upper()
            price_million = raw_price / 1_000_000 if currency == 'VND' or raw_price > 100_000 else raw_price
            item_url = item.get('url') or offer.get('url') or page_url
            item_url = urljoin(page_url, item_url)
            title = item.get('name') or offer.get('name') or ''
            identity = item.get('sku') or item.get('productID') or item_url
            identity = str(identity)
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


class Command(BaseCommand):
    help = 'Thu thập giá từ một trang công khai có JSON-LD và lưu ảnh chụp thị trường.'

    def add_arguments(self, parser):
        parser.add_argument('--source', choices=['chotot', 'bonbanh', 'khac'], required=True)
        parser.add_argument('--url', required=True, help='URL công khai được phép thu thập')
        parser.add_argument('--brand', required=True)
        parser.add_argument('--model', required=True)
        parser.add_argument('--year', type=int)

    def handle(self, *args, **options):
        page_url = options['url']
        parsed = urlparse(page_url)
        if parsed.scheme not in ('http', 'https'):
            raise CommandError('Chỉ hỗ trợ URL HTTP/HTTPS.')

        robots_url = f'{parsed.scheme}://{parsed.netloc}/robots.txt'
        robots = RobotFileParser()
        robots.set_url(robots_url)
        try:
            robots.read()
        except OSError as error:
            raise CommandError(f'Không đọc được robots.txt: {error}') from error
        if not robots.can_fetch(USER_AGENT, page_url):
            raise CommandError('robots.txt không cho phép thu thập URL này.')

        request = Request(page_url, headers={'User-Agent': USER_AGENT, 'Accept-Language': 'vi-VN,vi;q=0.9'})
        try:
            with urlopen(request, timeout=20) as response:
                html = response.read().decode(response.headers.get_content_charset() or 'utf-8', errors='replace')
        except OSError as error:
            raise CommandError(f'Không tải được nguồn: {error}') from error

        offers = extract_offers(html, page_url)
        if not offers:
            raise CommandError('Không tìm thấy giá JSON-LD. Nguồn có thể dùng JavaScript hoặc đã đổi cấu trúc.')

        updated = 0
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
