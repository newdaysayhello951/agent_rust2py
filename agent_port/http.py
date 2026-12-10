import json
import os
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ApiError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def load_env(path=Path('.env')):
    if not path.is_file():
        return
    for entry in path.read_text(encoding='utf-8-sig').splitlines():
        key, sep, value = entry.strip().removeprefix('export ').partition('=')
        if not sep or not key or key.startswith('#'):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] in '\"\'' and value[-1] == value[0]:
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


def open_http(url, *, method='GET', body=None, headers=None, timeout=60, attempts=1):
    headers = dict(headers or {})
    payload = None
    if body is not None:
        payload = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        headers.setdefault('Content-Type', 'application/json')
    request = Request(url, data=payload, headers=headers, method=method)
    for attempt in range(attempts):
        try:
            return urlopen(request, timeout=timeout)
        except HTTPError as exc:
            status = exc.code
            with exc:
                detail = exc.read(1500).decode(errors='replace')
            if status not in {408, 429, 500, 502, 503, 504} or attempt + 1 == attempts:
                raise ApiError(f'HTTP {status}: {detail}', status) from exc
        except (URLError, TimeoutError) as exc:
            if attempt + 1 == attempts:
                raise ApiError(f'Connection failed: {exc}') from exc
        time.sleep(min(2 ** attempt, 4))
    raise ValueError('attempts must be positive')


def request_json(url, **kwargs):
    with open_http(url, **kwargs) as response:
        data = response.read()
    return json.loads(data) if data else None


def post_json_with_windows_tls(url, *, headers, body, timeout=60):
    executable = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'curl.exe'
    options = [f'url = {json.dumps(url)}', 'header = "Content-Type: application/json"']
    options.extend(f'header = {json.dumps(f"{key}: {value}")}' for key, value in headers.items())
    options.append(f'data = {json.dumps(json.dumps(body, allow_nan=False))}')
    try:
        # Send credentials over stdin, keep certificate verification enabled, and do not follow redirects.
        result = subprocess.run([str(executable), '-q', '--silent', '--show-error', '--proto', '=https',
                                 '--max-time', str(timeout), '--write-out', '\n%{http_code}', '--config', '-'],
                                input='\n'.join(options).encode('utf-8'), capture_output=True, timeout=timeout + 5)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ApiError(f'Windows HTTPS 请求失败：{exc}') from exc
    if result.returncode:
        detail = result.stderr.decode('utf-8', errors='replace').strip()
        raise ApiError(f'Windows HTTPS 请求失败：{detail}')
    response, _, raw_status = result.stdout.rpartition(b'\n')
    if not raw_status.isdigit():
        raise ApiError('Windows HTTPS 请求没有返回有效的 HTTP 状态。')
    status = int(raw_status)
    if not 200 <= status < 300:
        detail = response[:1500].decode('utf-8', errors='replace')
        raise ApiError(f'HTTP {status}: {detail}', status)
    return json.loads(response) if response else None
