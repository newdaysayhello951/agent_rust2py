import json
import re
import sqlite3
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import ep09, ep11, ep12, ep13, ep14
from .code_sandbox import CodeSandbox
from .ep06 import EXPENSE_SYSTEM, open_expense_toolbox
from .ep08 import build_search_toolbox, search_compressor
from .ep10 import CONFIRMED_TOOLS, review_current_turn
from .file_explorer import FileExplorer
from .multi_agent import AgentNode, RunOptions, WorkflowContext, add_user_input


MEMORY_DB = Path('.study-agent/memory.db')
TERMINAL_ERRORS = (RuntimeError, OSError, ValueError, KeyError, sqlite3.Error)
HELP = """# EP15 终端命令

- `/help` 显示帮助
- `/new` 开始新会话
- `/status` 查看模型、会话和功能状态
- `/agents` 查看专家分工及交接目标
- `/tools` 查看各 Agent 的工具
- `/history [n]` 查看最近 n 个事件，默认 20
- `/remember` 或 `/save` 提取长期任务记忆
- `/clear` 清屏并重画横幅
- `/quit`、`/exit` 或 `/q` 退出

直接输入问题。行尾加反斜杠可继续输入下一行。"""

ROOT_INSTRUCTIONS = (
    '你是终端助手，用中文和 Markdown 回答。可直接完成普通对话、文件、记忆、计划和账目任务。'
    '需要实时检索或 GitHub 数据就交接给 researcher。用户要求算出数值时，'
    '即使是简单的乘法，也先交接给 math 使用计算器。'
    '需要运行代码、沙箱或技能就交接给 coder。交接后由接手的专家直接继续。'
    '文件和账目删除只在用户明确要求时提出，并尊重拒绝。根据真实工具结果答复。'
    + EXPENSE_SYSTEM
)


def warn(feature, error):
    print(f'{feature}暂不可用：{error}', file=sys.stderr)


def prompt_confirmations(pending):
    print('\n需要确认工具操作。')
    approve_all = False
    approvals = {}
    for item in pending:
        print(f'{item.name} {json.dumps(item.arguments, ensure_ascii=False)}')
    for item in pending:
        if not approve_all:
            try:
                reply = input(f'{item.name} [y] 同意  [n] 拒绝  [a] 同意本批：').strip().casefold()
            except EOFError:
                reply = ''
            approve_all = reply in {'a', 'all'}
            approved = approve_all or reply in {'y', 'yes'}
        else:
            approved = True
        approvals[item.tool_call_id] = approved
    return approvals


@dataclass
class TerminalApp:
    root: AgentNode
    options: RunOptions
    memory: ep11.TaskMemoryManager | None
    features: dict
    sandbox: CodeSandbox | None = None
    context: WorkflowContext = field(default_factory=WorkflowContext)

    def run_turn(self, prompt):
        self.context = WorkflowContext(session_id=self.context.session_id, events=self.context.events.copy(),
                                       state=self.context.state.copy(), usage=self.context.usage.copy())
        add_user_input(self.context, prompt)
        approval_rounds = 0

        def approve(pending):
            nonlocal approval_rounds
            approval_rounds += 1
            if approval_rounds > 5:
                raise RuntimeError('本轮已达到 5 批工具审批上限。')
            return self.options.confirm(pending)

        previous_events = len(self.context.events)
        try:
            result = self.root.execute(self.context, replace(self.options, confirm=approve))
        finally:
            if self.sandbox is not None:
                self.sandbox.close()
        speaker = (self.context.transfer_history[-1].split(' -> ')[-1] if self.context.transfer_history
                   else self.root.name)
        print(f'\n{speaker}>')
        render_markdown(result.output if isinstance(result.output, str)
                        else json.dumps(result.output, ensure_ascii=False, indent=2))
        if self.options.trace:
            report = self.context.to_dict()
            report['events'] = report['events'][previous_events:]
            print(json.dumps(report, ensure_ascii=False, indent=2))
        return result

    def status(self):
        features = '  '.join(f'{name}={"on" if enabled else "off"}' for name, enabled in self.features.items())
        transfers = '，'.join(self.context.transfer_history) or '无'
        print(f'模型：{self.options.client.model}\n会话：{self.context.session_id}\n'
              f'{features}\n事件：{len(self.context.events)}  上个 Agent 的工具轮数：{self.context.current_step}\n'
              f'上次交接：{transfers}')

    def banner(self):
        print('\nPython AI Agent · EP15')
        self.status()
        print('输入 /help 查看命令。')

    def remember(self):
        if self.memory is None:
            print('长期记忆不可用。')
        elif not self.context.events:
            print('当前会话还没有可保存的内容。')
        else:
            memory_id = self.memory.save(self.context.events)
            print(f'已保存任务记忆 {memory_id}。' if memory_id else '已有等价任务记忆。')

    def command(self, text):
        command, *args = text.split()
        if command in {'/quit', '/exit', '/q'}:
            return False
        if command == '/help':
            render_markdown(HELP)
        elif command == '/new':
            self.context = WorkflowContext()
            print(f'新会话：{self.context.session_id}')
        elif command == '/status':
            self.status()
        elif command in {'/agents', '/tools'}:
            for agent in (self.root, *self.root.children):
                print(f'\n{agent.name} · {agent.description}')
                targets = agent.transfer_targets()
                if command == '/agents':
                    print(f'  可交接给 {", ".join(targets)}')
                else:
                    tools = agent.tools | ({'transfer_to_agent': agent.transfer_tool(targets)} if targets else {})
                    for tool in sorted(tools.values(), key=lambda item: item.name):
                        flag = ' [需确认]' if tool.requires_confirmation else ''
                        print(f'  {tool.name}{flag}  {" ".join(tool.description.split())}')
        elif command == '/history':
            print_history(self.context, int(args[0]) if args else 20)
        elif command in {'/remember', '/save'}:
            self.remember()
        elif command == '/clear':
            if sys.stdout.isatty():
                print('\x1b[2J\x1b[H', end='', flush=True)
            self.banner()
        else:
            print(f'未知命令 {command}，输入 /help 查看帮助。')
        return True


def print_history(context, count):
    if count < 0:
        raise ValueError('/history 接收非负事件数。')
    events = context.events[-count:] if count else []
    if not events:
        print('没有历史事件。')
    for event in events:
        print(f'[{event.author}]')
        for item in event.content:
            if item['type'] == 'message':
                print(f"  {item['role']} {preview(item['content'], 500)}")
            elif item['type'] == 'tool_call':
                print(f"  调用 {item['name']} {preview(json.dumps(item['arguments'], ensure_ascii=False), 500)}")
            elif item['type'] == 'tool_result':
                print(f"  结果 {item['name']} [{item['status']}] {preview(item['content'], 200)}")


def preview(text, limit):
    return ' '.join(text[:limit].splitlines()) + ('…' if len(text) > limit else '')


def read_input():
    lines = []
    while True:
        label = ('...> ' if lines else '你> ') if sys.stdout.isatty() else ''
        try:
            line = input(label)
        except EOFError:
            return '\n'.join(lines) if lines else None
        if not line.endswith('\\'):
            return '\n'.join([*lines, line])
        lines.append(line[:-1])


def render_markdown(text):
    if not sys.stdout.isatty():
        print(text.rstrip())
        return
    fenced = False
    for line in text.rstrip().splitlines():
        if line.lstrip().startswith('```'):
            fenced = not fenced
            print(f'\x1b[2m{line}\x1b[0m')
        elif fenced:
            print(f'\x1b[36m{line}\x1b[0m')
        elif match := re.match(r'^#{1,6} (.*)', line):
            print(f'\x1b[1;36m{match[1]}\x1b[0m')
        else:
            line = re.sub(r'\*\*(.+?)\*\*', lambda m: f'\x1b[1m{m[1]}\x1b[0m', line)
            line = re.sub(r'`([^`]+)`', lambda m: f'\x1b[36m{m[1]}\x1b[0m', line)
            print(line)


@contextmanager
def open_app(client, *, root='.', trace=False, max_steps=None, memory_db=None, min_similarity=None,
             context_strategy=None, context_threshold=None, keep_recent=None, confirm=prompt_confirmations):
    with ExitStack() as stack:
        files = FileExplorer(root, client).toolbox()
        search_tools = build_search_toolbox()
        root_tools = files | ep12.build_process_tools()
        mcp_on = False
        try:
            root_tools.update(open_expense_toolbox(stack))
            mcp_on = True
        except TERMINAL_ERRORS as exc:
            warn('MCP', exc)
        for name in CONFIRMED_TOOLS.intersection(root_tools):
            root_tools[name] = replace(root_tools[name], requires_confirmation=True)

        memory = None
        try:
            path = Path(memory_db) if memory_db is not None else MEMORY_DB
            path.parent.mkdir(parents=True, exist_ok=True)
            minimum = ep11.DEFAULT_MIN_SIMILARITY if min_similarity is None else min_similarity
            memory = ep11.TaskMemoryManager(client, path, trace=trace, min_similarity=minimum)
        except TERMINAL_ERRORS as exc:
            warn('长期记忆', exc)

        sandbox, sandbox_tools, skills = None, {}, ''
        try:
            if (settings := ep13.settings_from()) is not None:
                if settings.skills_dir is not None and not settings.skills_dir.is_dir():
                    raise ValueError('SKILLS_DIR 必须是已有目录。')
                engine = CodeSandbox(settings.workspace, settings.skills_dir, ep13.wikipedia_revisions,
                                     backend=settings.backend)
                engine.find_engine()
                skills = ep13.skill_prompt(settings.skills_dir)
                sandbox_tools = ep13.build_code_tools(engine, settings.upload_root)
                sandbox = stack.enter_context(engine)
        except TERMINAL_ERRORS as exc:
            warn('沙箱', exc)

        stars = ep14.github_stars_tool()
        researcher = AgentNode('researcher', '用中文查证资料。网页资料用 web_search，GitHub Star 数用 github_stars，'
                               '保留来源和查询失败状态。需要继续计算或执行代码时可交接给 math 或 coder。',
                               {'web_search': search_tools['web_search'], stars.name: stars},
                               max_steps=12, description='网页检索与 GitHub 数据',
                               after_tool=(search_compressor(client, trace=trace),))
        math = AgentNode('math', '使用 calculator 做精确计算，用中文说明过程。复合任务可交接剩余部分。',
                         {'calculator': search_tools['calculator']}, max_steps=6, description='精确计算')
        coder = AgentNode('coder', '用中文处理代码任务。需要运行时使用已配置的沙箱工具，'
                          '报告实际输出或错误。需要宿主文件时可以列目录或读取。' + skills,
                          {name: tool for name, tool in files.items() if name in {'list_files', 'read_file'}}
                          | sandbox_tools,
                          max_steps=12, description='Python、Bash、文件与技能', after_tool=(ep13.code_result_status,))
        assistant = AgentNode('assistant', ROOT_INSTRUCTIONS, root_tools, max_steps=24,
                              description='通用助手和专家调度')
        assistant.set_sub_agents(researcher, math, coder)

        optimizer = ep09.ContextOptimizer(client, strategy=context_strategy or 'auto',
                                          token_threshold=context_threshold or ep09.DEFAULT_THRESHOLD,
                                          keep_recent=6 if keep_recent is None else keep_recent, trace=trace)
        callbacks = (memory.inject, optimizer) if memory else (optimizer,)
        if memory is not None:
            recall = memory.tool()
            for agent in (assistant, *assistant.children):
                agent.tools[recall.name] = recall
        options = RunOptions(client, trace, max_steps, confirm, before_llm=callbacks,
                             review_reply=review_current_turn(), batch_confirmations=True)
        features = {'mcp': mcp_on, 'code': bool(sandbox_tools), 'memory': memory is not None,
                    'skills': bool(skills), 'transfer': True}
        yield TerminalApp(assistant, options, memory, features, sandbox)


def run_terminal(client, prompt, *, interactive, remember=False, **kwargs):
    with open_app(client, **kwargs) as app:
        if not interactive:
            result = app.run_turn(prompt)
            if remember:
                app.remember()
            return result
        app.banner()
        while True:
            try:
                text, prompt = (prompt if prompt is not None else read_input()), None
                if text is None:
                    break
                text = text.strip()
                if not text:
                    continue
                if text.startswith('/'):
                    if not app.command(text):
                        break
                else:
                    app.run_turn(text)
            except TERMINAL_ERRORS as exc:
                print(f'错误：{exc}', file=sys.stderr)
            except KeyboardInterrupt:
                print()
                break
        print('再见。')
