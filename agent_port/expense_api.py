import argparse
import hmac
import json
import math
import os
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

from .http import load_env


DEFAULT_EXPENSE_API_KEY = 'dev-secret-key'
EXPENSE_FIELDS = ('description', 'amount', 'category', 'date')
SEED_EXPENSES = (
    ('Team lunch', 42.50, 'Food', '2026-07-02'),
    ('Monitor stand', 89.00, 'Office', '2026-07-05'),
    ('Client dinner', 120.00, 'Food', '2026-07-10'),
    ('Domain renewal', 14.99, 'Software', '2026-07-12'),
    ('Taxi to airport', 35.00, 'Travel', '2026-06-28'),
    ('Conference ticket', 350.00, 'Travel', '2026-06-15'),
)


def validate_expense_date(value):
    try:
        if date.fromisoformat(value).isoformat() == value:
            return value
    except (TypeError, ValueError) as exc:
        raise ValueError('date 必须是有效的 YYYY-MM-DD 日期。') from exc
    raise ValueError('date 必须是有效的 YYYY-MM-DD 日期。')


def validate_fields(body, *, partial):
    if not isinstance(body, dict):
        raise ValueError('请求体必须是 JSON 对象。')
    fields = {name: body[name] for name in EXPENSE_FIELDS if body.get(name) is not None}
    if not partial and len(fields) != len(EXPENSE_FIELDS):
        raise ValueError('新增账目需要 description、amount、category 和 date。')
    for name in ('description', 'category', 'date'):
        if name in fields and not isinstance(fields[name], str):
            raise ValueError(f'{name} 必须是文本。')
    if not partial and not fields['description'].strip():
        raise ValueError('description 不能为空。')
    if 'amount' in fields:
        amount = fields['amount']
        if type(amount) not in (int, float) or not math.isfinite(amount) or amount < 0:
            raise ValueError('amount 必须是非负的有限数字。')
        fields['amount'] = float(amount)
    if 'date' in fields:
        validate_expense_date(fields['date'])
    return fields


class ExpenseStore:
    def __init__(self):
        self.lock = Lock()
        self.items = {}
        for values in SEED_EXPENSES:
            self.create(dict(zip(EXPENSE_FIELDS, values)))

    def list(self, *, category=None, month=None):
        with self.lock:
            rows = [row.copy() for row in self.items.values()
                    if (category is None or row['category'].casefold() == category.casefold())
                    and (month is None or row['date'][:7] == month)]
        return sorted(rows, key=lambda row: row['date'])

    def get(self, expense_id):
        with self.lock:
            return self.items[expense_id].copy()

    def create(self, body):
        fields = validate_fields(body, partial=False)
        expense_id = str(uuid4())
        with self.lock:
            self.items[expense_id] = {'id': expense_id, **fields}
            return self.items[expense_id].copy()

    def update(self, expense_id, body):
        fields = validate_fields(body, partial=True)
        with self.lock:
            row = self.items[expense_id]
            row.update(fields)
            return row.copy()

    def delete(self, expense_id):
        with self.lock:
            del self.items[expense_id]

    def summary(self, month):
        rows = self.list(month=month)
        by_category = {}
        for row in rows:
            category = row['category']
            entry = by_category.setdefault(category, {'category': category, 'total': 0.0, 'count': 0})
            entry['total'] += row['amount']
            entry['count'] += 1
        return {'month': month, 'total': sum(row['amount'] for row in rows),
                'by_category': sorted(by_category.values(), key=lambda row: (-row['total'], row['category']))}


class ExpenseHandler(BaseHTTPRequestHandler):
    def send_payload(self, status, data, content_type=None):
        self.send_response(status)
        if content_type:
            self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        if data:
            self.wfile.write(data)

    def respond(self, status, value=None):
        if value is None:
            return self.send_payload(status, b'')
        data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.send_payload(status, data, 'application/json; charset=utf-8')

    def read_body(self):
        length = int(self.headers.get('Content-Length', '0'))
        if not 0 < length <= 2 * 1024 * 1024:
            raise ValueError('JSON 请求体为空或超过 2 MiB。')
        return json.loads(self.rfile.read(length))

    def dispatch(self):
        target = urlsplit(self.path)
        endpoint = target.path.rstrip('/')
        if endpoint == '/health' and self.command == 'GET':
            return self.send_payload(200, b'ok', 'text/plain; charset=utf-8')
        if endpoint != '/expenses' and not endpoint.startswith('/expenses/'):
            return self.respond(404, {'error': 'not found'})
        key = self.headers.get('x-api-key', '')
        if not hmac.compare_digest(key.encode(), self.server.api_key.encode()):
            return self.respond(401)

        store = self.server.store
        query = {name: values[0] for name, values in parse_qs(target.query, keep_blank_values=True).items()}
        try:
            if endpoint == '/expenses':
                if self.command == 'GET':
                    return self.respond(200, store.list(category=query.get('category'), month=query.get('month')))
                if self.command == 'POST':
                    return self.respond(201, store.create(self.read_body()))
            elif endpoint == '/expenses/summary':
                if self.command == 'GET':
                    return self.respond(200, store.summary(query.get('month')))
            else:
                expense_id = str(UUID(endpoint.removeprefix('/expenses/')))
                if self.command == 'GET':
                    return self.respond(200, store.get(expense_id))
                if self.command == 'PUT':
                    return self.respond(200, store.update(expense_id, self.read_body()))
                if self.command == 'DELETE':
                    store.delete(expense_id)
                    return self.respond(204)
        except KeyError:
            return self.respond(404, {'error': 'expense not found'})
        except (ValueError, OverflowError) as exc:
            return self.respond(400, {'error': str(exc)})
        return self.respond(405, {'error': 'method not allowed'})

    do_GET = do_POST = do_PUT = do_DELETE = dispatch


class ExpenseServer(ThreadingHTTPServer):
    def __init__(self, port=3000, *, api_key=None):
        self.api_key = api_key or os.getenv('EXPENSE_API_KEY') or DEFAULT_EXPENSE_API_KEY
        self.store = ExpenseStore()
        super().__init__(('127.0.0.1', port), ExpenseHandler)


def main():
    parser = argparse.ArgumentParser(description='Run the local expense tracker API')
    parser.add_argument('--port', type=int, default=3000)
    args = parser.parse_args()
    load_env()
    with ExpenseServer(args.port) as server:
        print(f'记账 API 已启动 http://127.0.0.1:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
