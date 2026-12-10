import re
from urllib.parse import urlencode, urlsplit
from xml.etree import ElementTree

from .http import ApiError, open_http


SEARCH_URL = 'https://www.bing.com/search'
MAX_FEED_BYTES = 1024 * 1024
CHINESE_TERM = re.compile(r'[\u3400-\u9fff]{2,}')


def parse_search_feed(data, max_results):
    try:
        root = ElementTree.fromstring(data)
    except ElementTree.ParseError as exc:
        raise ApiError('Bing 返回的内容无法解析为搜索结果。') from exc
    channel = root.find('channel')
    if root.tag != 'rss' or channel is None:
        raise ApiError('Bing 返回的内容缺少 RSS 搜索频道。')

    results = []
    seen = set()
    for item in channel.findall('item'):
        title = ' '.join(item.findtext('title', '').split())
        url = item.findtext('link', '').strip()
        content = ' '.join(item.findtext('description', '').split())
        try:
            link = urlsplit(url)
            valid = link.scheme in {'http', 'https'} and link.hostname
        except ValueError:
            continue
        if not title or not valid or url in seen:
            continue
        results.append({'title': title, 'url': url, 'content': content})
        seen.add(url)
        if len(results) >= max_results:
            break
    return results


def fetch_search_results(query, max_results):
    parameters = urlencode({'q': query, 'format': 'rss'})
    try:
        with open_http(f'{SEARCH_URL}?{parameters}', timeout=15,
                       headers={'Accept': 'application/rss+xml, application/xml, text/xml'}) as response:
            data = response.read(MAX_FEED_BYTES + 1)
    except ApiError as exc:
        raise ApiError(f'Bing 搜索请求失败。{exc}', exc.status) from exc
    if len(data) > MAX_FEED_BYTES:
        raise ApiError('Bing 搜索结果超出允许大小。')
    return parse_search_feed(data, max_results)


def covers_subject(results, terms):
    for row in results:
        text = f"{row['title']} {row['content']}"
        if all(term in text for term in terms):
            return True
    return False


def search_web(query, max_results=2):
    if not isinstance(query, str) or not query.strip():
        raise ValueError('搜索关键词不能为空。')
    if type(max_results) is not int or not 0 <= max_results <= 20:
        raise ValueError('max_results 必须是 0 到 20 之间的整数。')
    if max_results == 0:
        return {'results': []}

    results = fetch_search_results(query.strip(), max_results)
    terms = query.split()
    # A long, unbroken name may already contain the whole subject (e.g. a campus name).
    can_shorten = len(terms) > 2 or (len(terms) == 2 and len(terms[0]) >= 6)
    if can_shorten and all(CHINESE_TERM.fullmatch(term) for term in terms):
        subject = terms[:2] if len(terms) > 2 else terms[:1]
        if not covers_subject(results, terms[:2]):
            try:
                broader_results = fetch_search_results(' '.join(subject), max_results)
            except ApiError:
                broader_results = []
            if covers_subject(broader_results, subject):
                results = broader_results
    return {'results': results}
