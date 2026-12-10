import json
import sys
from datetime import date

from .http import ApiError
from .llm import messages_for
from .tools import build_toolbox


SYSTEM = (
    '你是一个助手。做精确的算术运算时调用 calculator，需要实时或外部资料时调用 web_search。'
    '根据工具返回的结果回答，引用网页信息时附上来源链接。工具报错时说明实际问题。'
)


def execute_tool(toolbox, call, *, context=None):
    name = call['function']['name']
    if name not in toolbox:
        raise ValueError(f'未注册工具 {name}。')
    arguments = json.loads(call['function']['arguments'])
    if not isinstance(arguments, dict):
        raise ValueError('工具参数必须是 JSON 对象。')
    tool = toolbox[name]
    if tool.accepts_context:
        return tool.execute(context, **arguments)
    return tool.execute(**arguments)


def tool_call_id(call):
    call_id = call.get('id') if isinstance(call, dict) else None
    if not isinstance(call_id, str) or not call_id:
        raise ApiError('模型返回的工具调用缺少 ID。')
    return call_id


def assistant_tool_message(message, calls):
    assistant = {'role': 'assistant', 'content': message.get('content'), 'tool_calls': calls}
    if message.get('reasoning_content') is not None:
        assistant['reasoning_content'] = message['reasoning_content']
    return assistant


def run_tool_call(toolbox, call, *, trace=False, context=None):
    if trace:
        print(f"[调用工具] {call.get('function')}", file=sys.stderr)
    status = 'success'
    try:
        value = execute_tool(toolbox, call, context=context)
        result = json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (ApiError, ArithmeticError, KeyError, OSError, TypeError, ValueError) as exc:
        status = 'error'
        result = json.dumps({'error': str(exc)}, ensure_ascii=False)
    if trace:
        print(f'[工具结果] {result}', file=sys.stderr)
    return result, status


def run_agent(client, prompt, *, toolbox=None, trace=False, max_tool_rounds=8, system=SYSTEM, review_reply=None):
    if max_tool_rounds < 0:
        raise ValueError('工具调用轮数上限不能为负数。')
    if toolbox is None:
        toolbox = build_toolbox()
    definitions = [tool.definition() for tool in toolbox.values()]
    messages = messages_for(prompt, f'今天是 {date.today().isoformat()}。{system}')

    for completed_rounds in range(max_tool_rounds + 1):
        message, _ = client.complete(messages.copy(), tools=definitions)
        calls = message.get('tool_calls') or []
        if not calls:
            content = message.get('content')
            if not isinstance(content, str) or not content.strip():
                raise ApiError('模型没有返回可显示的回复。')
            if review_reply is None:
                return content
            reply = review_reply(content, messages, can_retry=completed_rounds < max_tool_rounds)
            if reply is not None:
                return reply
            continue

        if completed_rounds == max_tool_rounds:
            raise RuntimeError(f'已达到 {max_tool_rounds} 轮工具调用上限。')
        messages.append(assistant_tool_message(message, calls))
        for call in calls:
            call_id = tool_call_id(call)
            result, _ = run_tool_call(toolbox, call, trace=trace)
            messages.append({'role': 'tool', 'tool_call_id': call_id, 'content': result})
