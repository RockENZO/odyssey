"""Bound remote reads and keep the visible text limits honest."""
import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote

import pytest

from odyssey.tools import web


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == '/error':
            self.send_error(500, 'boom')
            return
        if self.path.startswith('/search'):
            status, body = self.server.search
            self.send_response(status)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body.encode())))
            self.end_headers()
            self.wfile.write(body.encode())
            return
        if self.path == '/big':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            chunk = b'<p>' + b'x' * 65_530 + b'</p>'
            try:
                for _ in range(2_000):  # 128 MB if the client reads everything
                    self.wfile.write(chunk)
                    self.server.bytes_written += len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        body = b'<html><head><style>p{color:red}</style></head><body><script>hidden()</script><p>Hello <b>world</b></p></body></html>'
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def site():
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.bytes_written = 0
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def url_for(server, path='/'):
    return f'http://127.0.0.1:{server.server_port}{path}'


def test_read_url_extracts_visible_text(site):
    result = asyncio.run(web.read_url(url_for(site)))
    assert result == 'Hello world'


def test_read_url_stops_after_the_byte_budget(site):
    result = asyncio.run(web.read_url(url_for(site, '/big')))
    assert result.endswith('... [truncated]')
    assert len(result) == web.MAX_URL_TEXT_CHARS + len('... [truncated]')
    # The server would send 128 MB; a bounded client must disconnect early.
    assert site.bytes_written < 8_000_000


def test_read_url_reports_http_errors(site):
    result = asyncio.run(web.read_url(url_for(site, '/error')))
    assert result.startswith('Failed to read URL:')


def search(site, monkeypatch, status, body):
    """Run web_search with the library backend down and the fallback served locally."""
    async def down(query, max_results):
        return None

    site.search = (status, body)
    monkeypatch.setattr(web, '_search_duckduckgo', down)
    monkeypatch.setattr(web, 'SEARCH_URL', url_for(site, '/search'))
    return asyncio.run(web.web_search('q'))


def result_link(href):
    return (f'<a rel="nofollow" class="result__a" href="{href}">Q&amp;A <b>page</b></a>'
            '<a class="result__snippet" href="x">It&#x27;s here</a>')


@pytest.mark.parametrize('status, body, reason', [
    (202, '<div class="anomaly-modal__mask">Unfortunately, bots use DuckDuckGo too.</div>', 'human check'),
    (200, '<div class="anomaly-modal__mask"></div>', 'human check'),
    (500, 'boom', 'HTTP 500'),
])
def test_blocked_search_is_not_reported_as_no_results(site, monkeypatch, status, body, reason):
    result = search(site, monkeypatch, status, body)
    assert result.startswith('Search failed:')
    assert reason in result


def test_unreachable_search_is_not_reported_as_no_results(monkeypatch):
    async def down(query, max_results):
        return None

    monkeypatch.setattr(web, '_search_duckduckgo', down)
    monkeypatch.setattr(web, 'SEARCH_URL', 'http://127.0.0.1:1/')
    assert asyncio.run(web.web_search('q')).startswith('Search failed: could not reach DuckDuckGo')


def test_bad_proxy_setting_is_reported_not_raised(site, monkeypatch):
    monkeypatch.setenv('NO_PROXY', '[::1]')
    monkeypatch.setenv('no_proxy', '[::1]')
    assert 'could not reach DuckDuckGo' in search(site, monkeypatch, 200, '')


def test_search_without_matches_still_says_so(site, monkeypatch):
    assert search(site, monkeypatch, 200, '<p>nothing</p>') == 'No results found.'


def test_fallback_results_have_openable_urls_and_plain_text(site, monkeypatch):
    target = url_for(site, '/?a=1&b=2')
    wrapped = '//duckduckgo.com/l/?uddg=' + quote(target, safe='') + '&amp;rut=abc'
    result = search(site, monkeypatch, 200, result_link(wrapped))
    assert result.splitlines()[:3] == ['1. Q&A page', f'   URL: {target}', "   It's here"]
    assert asyncio.run(web.read_url(target)) == 'Hello world'


@pytest.mark.parametrize('href, expected', [
    ('https://example.org/a?x=1&amp;y=2', 'https://example.org/a?x=1&y=2'),
    ('https://example.org/l/?uddg=https%3A%2F%2Fevil.test', 'https://example.org/l/?uddg=https%3A%2F%2Fevil.test'),
    ('//duckduckgo.com/l/?rut=abc', 'https://duckduckgo.com/l/?rut=abc'),
])
def test_other_links_are_kept(href, expected):
    assert web._result_url(href) == expected
