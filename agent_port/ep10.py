import json
import sys
from _thread import LockType
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime
from threading import Lock
from uuid import uuid4

from .ep06 import EXPENSE_SYSTEM, connect_expenses, expense_reply_review
from .ep07 import Agent, ExecutionContext
from .ep08 import WEB_SEARCH_INSTRUCTIONS, build_search_toolbox, search_compressor
from .file_explorer import FileExplorer


CONFIRMED_TOOLS = {'delete_file', 'delete_expense'}
HELP = '''直接输入问题可以在同一会话里继续追问。
  /help     显示帮助
  /new      开始新会话
  /session  查看当前会话 ID
  /quit     退出（也可用 /exit）'''


@dataclass
class Session:
    session_id: str = field(default_factory=lambda: str(uuid4()))
    events: list = field(default_factory=list)
    state: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    lock: LockType = field(default_factory=Lock, repr=False)


def instructions():
    return (
        f'你是一位准确、简洁的终端助手。当前本地时间为 {datetime.now():%Y-%m-%d %H:%M:%S}。'
        '根据信息是否需要核对，使用网页搜索、计算器、账目或文件工具。'
        '处理文件时，先根据目录和实际读取结果核对资料。压缩包可先解压再列目录。'
        '只有用户明确要求才能请求删除文件或账目。确认被拒绝后，停止同一次删除。'
        f'{WEB_SEARCH_INSTRUCTIONS}{EXPENSE_SYSTEM}'
    )


def review_current_turn():
    review = expense_reply_review()

    def review_reply(content, messages, *, can_retry):
        start = next(index for index in range(len(messages) - 1, 0, -1) if messages[index]['role'] == 'user')
        current = [messages[0], *messages[start:]]
        answer = review(content, current, can_retry=can_retry)
        messages[0] = current[0]
        return answer

    return review_reply


class SessionAgent:
    def __init__(self, agent, *, prepare_turn=None):
        self.agent = agent
        self.prepare_turn = prepare_turn
        self.sessions = {}

    def new_session(self):
        session = Session()
        self.sessions[session.session_id] = session
        return session

    def run(self, session_id, prompt, *, trace=False, confirm=None):
        session = self.sessions[session_id]
        turn = self.prepare_turn() if self.prepare_turn else nullcontext((self.agent, ''))
        with session.lock, turn as (agent, extra_instructions):
            context = ExecutionContext(instructions=instructions() + extra_instructions,
                                       events=session.events, state=session.state)
            try:
                return agent.run(prompt, trace=trace, context=context, confirm=confirm,
                                 review_reply=review_current_turn())
            finally:
                for key, tokens in context.usage.items():
                    session.usage[key] = session.usage.get(key, 0) + tokens
                context.events = session.events.copy()
                context.state = session.state.copy()


def confirm_operation(name, arguments):
    operation = '删除' if name in CONFIRMED_TOOLS else '工具操作'
    print(f'\n需要确认{operation}。工具 {name}，参数 {json.dumps(arguments, ensure_ascii=False)}')
    try:
        return input('确认执行？[y/N] ').strip().casefold() == 'y'
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def confirm_pending(pending):
    return {item.tool_call_id: confirm_operation(item.name, item.arguments) for item in pending}


def run_turn(agent, session, prompt, *, trace):
    result = agent.run(session.session_id, prompt, trace=trace, confirm=confirm_pending)
    context = result.context
    events = [event for event in context.events if event.execution_id == context.execution_id]
    if not trace:
        for event in events:
            for item in event.content:
                if item['type'] == 'tool_call':
                    arguments = json.dumps(item['arguments'], ensure_ascii=False)
                    print(f"[调用工具] {item['name']} {arguments}")
                elif item['type'] == 'tool_result':
                    content = item['content']
                    preview = content[:500] + ('…' if len(content) > 500 else '')
                    print(f"[工具结果] {item['name']} [{item['status']}] {preview}")
    print(f'\n助手：{result.output}')
    total = session.usage
    if total:
        print(f"（本次 {context.current_step} 步，{context.usage.get('total_tokens', 0)} tokens。"
              f"会话累计输入 {total.get('prompt_tokens', 0)}，输出 {total.get('completion_tokens', 0)}，"
              f"合计 {total.get('total_tokens', 0)} tokens。）")
    if trace:
        record = context.to_dict()
        record['session_id'] = session.session_id
        record['events'] = [event.to_dict() for event in events]
        print(json.dumps(record, ensure_ascii=False, indent=2))
    return result


def chat_loop(agent, session, prompt=None, *, trace=False, version='ep10'):
    print(f'Python AI Agent · {version.upper()}\n输入 /help 查看命令，输入 /quit 退出。')
    while True:
        if prompt is None:
            try:
                prompt = input(f'\n你 [{session.session_id[:8]}]> ')
            except (EOFError, KeyboardInterrupt):
                print('\n再见！')
                return
        command = prompt.strip()
        prompt = None
        if not command:
            continue
        if command in {'/quit', '/exit'}:
            print('再见！')
            return
        if command == '/new':
            session = agent.new_session()
            print(f'已开始新会话：{session.session_id[:8]}')
        elif command == '/session':
            print(f'当前会话：{session.session_id}')
        elif command == '/help':
            print(HELP)
        elif command.startswith('/'):
            print(f'未知命令 {command}。输入 /help 查看命令。')
        else:
            try:
                run_turn(agent, session, command, trace=trace)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                print(f'执行失败：{exc}', file=sys.stderr)


def run_terminal(client, prompt, *, root, interactive, trace=False, max_steps=12, before_llm=(),
                 extra_tools=None, version='ep10', turn_tools=None, turn_after_tool=()):
    explorer = FileExplorer(root, client)
    with connect_expenses() as mcp:
        toolbox = build_search_toolbox() | mcp.toolbox() | explorer.toolbox()
        if extra_tools:
            toolbox.update(extra_tools)
        for name in CONFIRMED_TOOLS.intersection(toolbox):
            toolbox[name] = replace(toolbox[name], requires_confirmation=True)
        after_tool = (search_compressor(client, trace=trace),)
        agent = Agent(client, toolbox, max_steps=max_steps, after_tool=after_tool, before_llm=before_llm)

        @contextmanager
        def prepare_turn():
            with turn_tools() as (tools, extra_instructions):
                yield (Agent(client, toolbox | tools, max_steps=max_steps, ordered_tools=True,
                             after_tool=after_tool + turn_after_tool, before_llm=before_llm),
                       extra_instructions)

        sessions = SessionAgent(agent, prepare_turn=prepare_turn if turn_tools else None)
        session = sessions.new_session()
        if interactive:
            chat_loop(sessions, session, prompt, trace=trace, version=version)
            return None
        return run_turn(sessions, session, prompt, trace=trace)
