import json
from contextlib import ExitStack

from .ep05 import SYSTEM, run_agent as run_tool_loop
from .expense_mcp import INVALID_EXPENSE_ID, normalize_description
from .mcp import McpClient
from .tools import build_toolbox


EXPENSE_SYSTEM = (
    '遇到查询、统计、新增、修改或删除账目的请求，调用对应的记账工具。'
    '查询金额时以工具返回为准。将相对日期换成准确的日期或月份后传入工具。'
    '按描述或日期修改、删除时，先调用 list_expenses，传入已知的 date、description 等筛选条件。'
    '找到唯一匹配的记录后，把返回的 UUID 用作 id。'
    '识别目标时可忽略描述里的空格，同时核对日期和分类。匹配不唯一时，请用户确认具体账目。'
    '只有写入工具成功返回才能确认操作完成；查询结果只代表账本当前的数据。'
)
WRITE_TOOLS = {'create_expense': '新增账目', 'update_expense': '修改账目', 'delete_expense': '删除账目'}
RETRY_WRITE = (
    '刚才的写入因 id 不是 UUID 已被拒绝。请根据用户原始请求查找唯一匹配的账目，'
    '使用工具返回的 UUID 重试对应操作。只有工具返回成功才可报告写入完成。'
)


def connect_expenses():
    return McpClient('agent_port.expense_mcp')


def open_expense_toolbox(stack):
    with ExitStack() as opening:
        client = opening.enter_context(connect_expenses())
        tools = client.toolbox()
        stack.enter_context(opening.pop_all())
        return tools


def matches_retry(failure, name, arguments, descriptions):
    failed_name, original, error = failure
    if failed_name != name or not isinstance(original, dict) or not isinstance(arguments, dict):
        return False
    if original == arguments:
        return True
    if not error.startswith(INVALID_EXPENSE_ID):
        return False
    original_id = original.get('id')
    description = descriptions.get(arguments.get('id'), '')
    if not isinstance(original_id, str) or not description:
        return False
    same_description = normalize_description(original_id) == normalize_description(description)
    return same_description and {**original, 'id': arguments.get('id')} == arguments


def failed_writes(messages):
    calls = {}
    descriptions = {}
    failures = []
    for message in messages:
        if message['role'] == 'assistant':
            calls.update((call['id'], call.get('function')) for call in message.get('tool_calls', []))
        if message['role'] != 'tool':
            continue
        function = calls[message['tool_call_id']]
        if not isinstance(function, dict) or not isinstance(function.get('name'), str):
            continue
        name = function['name']
        result = json.loads(message['content'])
        if name in {'get_expense', 'list_expenses', 'create_expense'}:
            rows = result if isinstance(result, list) else [result]
            for row in rows:
                if isinstance(row, dict) and isinstance(row.get('id'), str) and isinstance(row.get('description'), str):
                    descriptions[row['id']] = row['description']
        if name not in WRITE_TOOLS:
            continue
        try:
            arguments = json.loads(function['arguments'])
        except (KeyError, TypeError, ValueError):
            arguments = None
        if isinstance(result, dict) and 'error' in result:
            failure = (name, arguments, result['error'])
            if failure not in failures:
                failures.append(failure)
        else:
            for index, failure in enumerate(failures):
                if matches_retry(failure, name, arguments, descriptions):
                    failures.pop(index)
                    break
    return failures


def expense_reply_review():
    retried = False

    def review(content, messages, *, can_retry):
        nonlocal retried
        failures = failed_writes(messages)
        if not failures:
            return content
        if can_retry and not retried and any(error.startswith(INVALID_EXPENSE_ID) for _, _, error in failures):
            retried = True
            system = messages[0]
            messages[0] = {**system, 'content': f"{system['content']}\n{RETRY_WRITE}"}
            return None
        details = '\n'.join(f'{WRITE_TOOLS[name]}失败：{error}' for name, _, error in failures)
        return details

    return review


def run_agent(client, prompt, *, trace=False):
    with connect_expenses() as mcp:
        toolbox = build_toolbox() | mcp.toolbox()
        return run_tool_loop(client, prompt, toolbox=toolbox, trace=trace, system=SYSTEM + EXPENSE_SYSTEM,
                             review_reply=expense_reply_review())
