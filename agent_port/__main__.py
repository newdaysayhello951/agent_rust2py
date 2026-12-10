import argparse
import json
import sqlite3
import sys
from functools import partial

from . import ep04, ep05, ep06, ep07, ep08, ep09, ep10, ep11, ep12, ep13, ep14, gaia
from .http import load_env
from .llm import ChatClient, messages_for


TERMINAL_VERSIONS = {'ep10', 'ep11', 'ep12', 'ep13'}
MEMORY_VERSIONS = {'ep11', 'ep12', 'ep13'}
PROCESS_VERSIONS = {'ep12', 'ep13'}


def dump(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog='python -m agent_port')
    parser.add_argument('version', choices=['ep04', 'ep05', 'ep06', 'ep07', 'ep08', 'ep09', 'ep10', 'ep11', 'ep12', 'ep13', 'ep14'])
    parser.add_argument('action', nargs='?', choices=['chat', 'stream', 'plan', 'plan-json', 'gaia', 'agent', 'mcp', 'files', 'rag', 'search', 'recall', 'research', 'sandbox', 'transfer', 'sequential', 'parallel', 'loop', 'composite', 'agent-tool'])
    parser.add_argument('prompt', nargs='?')
    parser.add_argument('--model')
    parser.add_argument('--limit', type=int, default=3)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--trace', action='store_true', help='show tool calls and results, plus execution history from ep07')
    parser.add_argument('--max-steps', type=int, help='maximum model requests per agent in a task or workflow')
    parser.add_argument('--tool', help='call a named tool with mcp; omit to list tools')
    parser.add_argument('--tool-args', default='{}', help='arguments for --tool as a JSON object')
    parser.add_argument('--root', help='directory for local file tools (default: current directory)')
    parser.add_argument('--file', help='text file for rag (ep08+); omit to search the web')
    parser.add_argument('--context-strategy', choices=ep09.STRATEGIES, help='context optimization strategy (EP09+)')
    parser.add_argument('--context-threshold', type=int, help='estimated token threshold (EP09+, default: 20000)')
    parser.add_argument('--keep-recent', type=int, help='number of recent messages to keep (EP09+)')
    parser.add_argument('--memory-db', help='SQLite task memory file (EP11+, default: task_memories.db)')
    parser.add_argument('--memory-min-similarity', type=float, default=None,
                        help='minimum cosine similarity for recall (EP11+, default: 0.40)')
    parser.add_argument('--remember', action='store_true', help='save this completed task as a memory (EP11+ agent)')
    args = parser.parse_args(argv)
    workflow_action = args.version == 'ep14'
    if workflow_action:
        args.action = args.action or 'transfer'
        if args.action not in ep14.DEFAULT_PROMPTS:
            parser.error(f'ep14 可选模式为 {", ".join(ep14.DEFAULT_PROMPTS)}。')
    elif args.action in ep14.DEFAULT_PROMPTS:
        parser.error('多 Agent 工作流从 ep14 开始提供。')
    if args.action is None:
        if args.version not in TERMINAL_VERSIONS:
            parser.error('需要指定 action。')
        args.action = 'chat'
    if args.version == 'ep15' and args.action not in {'chat', 'agent'}:
        parser.error('ep15 提供交互式 chat 和单次 agent。')
    terminal_chat = args.version in TERMINAL_VERSIONS and args.action == 'chat'
    if args.action == 'research' and args.version not in PROCESS_VERSIONS:
        parser.error('research 命令从 ep12 开始提供。')
    if args.action == 'sandbox' and args.version != 'ep13':
        parser.error('sandbox 命令从 ep13 开始提供。')
    sandbox_action = args.version == 'ep13' and args.action in {'sandbox', 'research'}
    if args.action == 'recall' and (args.version not in MEMORY_VERSIONS or args.prompt is None):
        parser.error('用 ep11 recall "问题描述" 检索任务记忆。')
    if args.remember and (args.version not in MEMORY_VERSIONS or args.action != 'agent' or args.prompt is None):
        parser.error('--remember 用于 ep11 及以上的 agent "任务"。')
    memory_action = args.version in MEMORY_VERSIONS and args.action in {'chat', 'agent', 'gaia', 'recall'}
    if args.memory_db is not None and not memory_action:
        parser.error('--memory-db 用于 ep11 及以上的 chat、agent、gaia 或 recall。')
    if args.memory_min_similarity is not None:
        if not memory_action:
            parser.error('--memory-min-similarity 用于 ep11 及以上的 chat、agent、gaia 或 recall。')
        if not -1.0 <= args.memory_min_similarity <= 1.0:
            parser.error('--memory-min-similarity 必须在 -1 到 1 之间。')
    if args.prompt is None and not terminal_chat:
        if workflow_action:
            args.prompt = ep14.DEFAULT_PROMPTS[args.action]
        elif sandbox_action:
            args.prompt = ep13.DEFAULT_PROMPT
        elif args.action == 'research':
            args.prompt = ep12.DEFAULT_RESEARCH_PROMPT
        else:
            args.prompt = '请帮我安排一个 Python 学习计划。'
    if args.action == 'agent' and args.version == 'ep04':
        parser.error('agent 命令从 ep05 开始提供。')
    if args.action == 'mcp' and args.version in {'ep04', 'ep05'}:
        parser.error('mcp 命令从 ep06 开始提供。')
    if args.action in {'files', 'rag', 'search'} and args.version not in {'ep08', 'ep09', *TERMINAL_VERSIONS}:
        parser.error('files、rag 和 search 命令从 ep08 开始提供。')
    if args.action == 'files' and args.root is None:
        parser.error('files 需要 --root 指定目录。')
    if args.max_steps is not None:
        if not workflow_action and not terminal_chat and args.action not in {'research', 'sandbox'} and (
            args.version not in {'ep07', 'ep08', 'ep09', *TERMINAL_VERSIONS} or args.action not in {'agent', 'files'}
        ):
            parser.error('--max-steps 可用于 agent、files、交互式 chat、research、sandbox 和 ep14 工作流。')
        if args.max_steps < 1:
            parser.error('--max-steps 必须大于零。')
    if any(value is not None for value in (args.context_strategy, args.context_threshold, args.keep_recent)):
        if not terminal_chat and (args.version not in {'ep09', *TERMINAL_VERSIONS}
                                  or args.action not in {'agent', 'files', 'gaia', 'research', 'sandbox'}):
            parser.error('上下文优化参数可用于 ep09 及以上的 agent、files、gaia、research、sandbox 和交互式 chat。')
        if any(value is not None and value < 1 for value in (args.context_threshold, args.keep_recent)):
            parser.error('--context-threshold 和 --keep-recent 必须大于零。')
    return args


def print_agent_result(result, trace):
    print(result.output)
    if trace:
        dump(result.context.to_dict())


def run(args):
    if args.action == 'search':
        dump(ep08.search_web(args.prompt, max_results=args.limit))
        return
    if args.action == 'mcp':
        with ep06.connect_expenses() as mcp:
            if args.tool is None:
                dump(mcp.list_tools())
            else:
                arguments = json.loads(args.tool_args)
                if not isinstance(arguments, dict):
                    raise ValueError('--tool-args 必须是 JSON 对象。')
                if args.version in TERMINAL_VERSIONS and args.tool in ep10.CONFIRMED_TOOLS:
                    if not ep10.confirm_operation(args.tool, arguments):
                        dump({'error': '用户未确认这次删除操作。'})
                        return
                dump(mcp.call_tool(args.tool, **arguments))
        return
    client = ChatClient(args.model)
    if args.version == 'ep15':
        ep15.run_terminal(client, args.prompt, root=args.root or '.', interactive=args.action == 'chat',
                          trace=args.trace, max_steps=args.max_steps, remember=args.remember,
                          memory_db=args.memory_db, min_similarity=args.memory_min_similarity,
                          context_strategy=args.context_strategy, context_threshold=args.context_threshold,
                          keep_recent=args.keep_recent)
        return
    if args.version == 'ep14':
        result = ep14.run_demo(client, args.action, args.prompt, trace=args.trace, max_steps=args.max_steps,
                               root=args.root or '.')
        ep14.print_result(result, args.trace)
        return
    context_options = {}
    terminal = args.version in TERMINAL_VERSIONS and args.action in {'chat', 'agent'}
    memory = None
    if args.version in MEMORY_VERSIONS and args.action in {'chat', 'agent', 'gaia', 'recall'}:
        minimum = ep11.DEFAULT_MIN_SIMILARITY if args.memory_min_similarity is None else args.memory_min_similarity
        memory = ep11.TaskMemoryManager(client, args.memory_db or ep11.DEFAULT_MEMORY_DB, trace=args.trace,
                                        min_similarity=minimum)
        if args.action == 'recall':
            dump({'results': memory.search(args.prompt, args.limit)})
            return
        recall = memory.tool()
        context_options['extra_tools'] = {recall.name: recall}
    if args.version in PROCESS_VERSIONS and (terminal or args.action == 'gaia'):
        context_options.setdefault('extra_tools', {}).update(ep12.build_process_tools())
    sandbox_action = args.version == 'ep13' and args.action in {'sandbox', 'research'}
    if terminal or (args.version in {'ep09', *TERMINAL_VERSIONS}
                    and args.action in {'agent', 'files', 'gaia', 'research', 'sandbox'}):
        optimizer = ep09.ContextOptimizer(client, strategy=args.context_strategy or 'auto',
                                          token_threshold=args.context_threshold or ep09.DEFAULT_THRESHOLD,
                                          keep_recent=args.keep_recent or (6 if terminal else None), trace=args.trace)
        context_options['before_llm'] = (memory.inject, optimizer) if memory else (optimizer,)
    if sandbox_action:
        settings = ep13.settings_from(explicit=True)
        result = ep13.run_sandbox(client, args.prompt, settings=settings, trace=args.trace,
                                  max_steps=args.max_steps or 12, **context_options)
        print_agent_result(result, args.trace)
    elif args.action == 'research':
        result = ep12.run_research(client, args.prompt, trace=args.trace, max_steps=args.max_steps or 10,
                                   **context_options)
        print_agent_result(result, args.trace)
    elif terminal:
        if args.version == 'ep13' and (settings := ep13.settings_from()) is not None:
            context_options['turn_tools'] = partial(ep13.open_tools, settings)
            context_options['turn_after_tool'] = (ep13.code_result_status,)
        result = ep10.run_terminal(client, args.prompt, root=args.root or '.', interactive=args.action == 'chat',
                                   trace=args.trace, max_steps=args.max_steps or 12, version=args.version,
                                   **context_options)
        if args.remember:
            events = [event for event in result.context.events if event.execution_id == result.context.execution_id]
            memory_id = memory.save(events)
            if memory_id is None:
                print('[任务记忆] 已有等价记录。')
            else:
                print(f'[任务记忆] 已保存 {memory_id} 到 {memory.store.path}')
    elif args.action in {'plan', 'plan-json'}:
        dump(ep04.make_plan(client, args.prompt, json_mode=args.action == 'plan-json'))
    elif args.action == 'stream':
        for fragment in client.stream(messages_for(args.prompt)):
            print(fragment, end='', flush=True)
        print()
    elif args.action == 'gaia':
        rows = gaia.load_level1(args.limit, args.offset)
        if args.version in {'ep08', 'ep09', *TERMINAL_VERSIONS}:
            if args.version in PROCESS_VERSIONS:
                context_options['ordered_tools'] = True
            dump(ep08.evaluate_gaia(client, rows, **context_options))
        else:
            results = gaia.evaluate(rows, client)
            dump({'model': client.model, 'correct': sum(row['correct'] for row in results), 'results': results})
    elif args.action == 'files':
        max_steps = 20 if args.max_steps is None else args.max_steps
        result = ep08.explore_files(client, args.prompt, args.root, trace=args.trace, max_steps=max_steps,
                                    **context_options)
        print_agent_result(result, args.trace)
    elif args.action == 'rag':
        dump(ep08.run_rag(client, args.prompt, args.file))
    elif args.action == 'agent':
        if args.version in {'ep07', 'ep08', 'ep09'}:
            release = ep07 if args.version == 'ep07' else ep08
            max_steps = 8 if args.max_steps is None else args.max_steps
            result = release.run_agent(client, args.prompt, trace=args.trace, max_steps=max_steps, **context_options)
            print_agent_result(result, args.trace)
        else:
            release = ep06 if args.version == 'ep06' else ep05
            print(release.run_agent(client, args.prompt, trace=args.trace))
    else:
        message, _ = client.complete(messages_for(args.prompt))
        print(message.get('content') or '')


def main(argv=None):
    args = parse_args(argv)
    try:
        load_env()
        run(args)
    except (RuntimeError, OSError, ValueError, KeyError, sqlite3.Error) as exc:
        print(f'错误：{exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
