import os
from urllib.parse import urlencode
from uuid import UUID

from .expense_api import DEFAULT_EXPENSE_API_KEY, validate_expense_date
from .http import ApiError, load_env, request_json
from .llm import object_schema
from .mcp import serve_stdio
from .tools import Tool


DEFAULT_EXPENSE_API_URL = 'http://127.0.0.1:3000'
MONTH = {'type': 'string', 'description': 'Month in YYYY-MM format.'}
ID = {
    'type': 'string',
    'format': 'uuid',
    'description': 'The UUID in the id field of an existing expense. Use list_expenses to look up a description or date.',
}
INVALID_EXPENSE_ID = '账目 ID 必须是 UUID。'
EXPENSE_PROPERTIES = {
    'description': {'type': 'string'},
    'amount': {'type': 'number', 'minimum': 0},
    'category': {'type': 'string', 'description': 'Expense category such as Food or Software.'},
    'date': {'type': 'string', 'description': 'Expense date in YYYY-MM-DD format.'},
}


def normalize_description(description):
    return ''.join(description.split()).casefold()


def build_expense_tools():
    base = (os.getenv('EXPENSE_API_URL') or DEFAULT_EXPENSE_API_URL).rstrip('/')
    headers = {'x-api-key': os.getenv('EXPENSE_API_KEY') or DEFAULT_EXPENSE_API_KEY}

    def request(method, suffix='', *, body=None, **filters):
        query = urlencode({name: value for name, value in filters.items() if value is not None})
        url = f'{base}/expenses{suffix}'
        if query:
            url += f'?{query}'
        try:
            return request_json(url, method=method, body=body, headers=headers, timeout=10)
        except ApiError as exc:
            if exc.status is None:
                raise ApiError(f'无法连接记账 API（{base}）。请先运行 python -m agent_port.expense_api。') from exc
            raise ApiError(f'记账 API 返回 {exc}', exc.status) from exc

    def by_id(expense_id):
        try:
            return '/' + str(UUID(expense_id))
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(INVALID_EXPENSE_ID + '请先用 list_expenses 查到目标账目，再传入结果中的 id。') from exc

    def list_expenses(category=None, month=None, date=None, description=None):
        if date is not None:
            validate_expense_date(date)
            if month is None:
                month = date[:7]
        if description is not None and not isinstance(description, str):
            raise ValueError('description 必须是文本。')
        normalized = normalize_description(description) if description is not None else None
        rows = request('GET', category=category, month=month)
        return [row for row in rows
                if (date is None or row['date'] == date)
                and (normalized is None or normalize_description(row['description']) == normalized)]

    tools = [
        Tool('list_expenses', 'Find expenses by category, month, exact date or exact description. Returns expense UUIDs.',
             object_schema({
                 'category': EXPENSE_PROPERTIES['category'],
                 'month': MONTH,
                 'date': EXPENSE_PROPERTIES['date'],
                 'description': {'type': 'string', 'description': 'Exact description, ignoring whitespace and case.'},
             }, required=[]), list_expenses),
        Tool('get_expense', 'Get one expense by its ID.', object_schema({'id': ID}),
             lambda id: request('GET', by_id(id))),
        Tool('create_expense', 'Create an expense with a description, amount, category and date.',
             object_schema(EXPENSE_PROPERTIES), lambda **fields: request('POST', body=fields)),
        Tool('update_expense', 'Update an expense by the actual UUID returned by the expense lookup.',
             object_schema({'id': ID, **EXPENSE_PROPERTIES}, required=['id']),
             lambda id, **fields: request('PUT', by_id(id), body=fields)),
        Tool('delete_expense', 'Delete an expense by the actual UUID returned by the expense lookup.', object_schema({'id': ID}),
             lambda id: request('DELETE', by_id(id))),
        Tool('get_summary', 'Get total spending and totals by category, optionally for one month.',
             object_schema({'month': MONTH}, required=[]), lambda month=None: request('GET', '/summary', month=month)),
    ]
    return {tool.name: tool for tool in tools}


def main():
    load_env()
    serve_stdio(build_expense_tools(), server_name='expense-mcp-server')


if __name__ == '__main__':
    main()
