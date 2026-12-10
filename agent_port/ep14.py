import json
import os
import re
import sys
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from datetime import datetime, timezone

from . import ep12, ep13
from .ep06 import open_expense_toolbox
from .ep08 import build_search_toolbox, search_compressor
from .ep10 import CONFIRMED_TOOLS, confirm_pending, review_current_turn
from .file_explorer import FileExplorer
from .http import ApiError, request_json
from .llm import object_schema
from .multi_agent import (AgentNode, LoopWorkflow, ParallelWorkflow, RunOptions, SequentialWorkflow,
                          WorkflowContext, add_user_input, agent_tool)
from .tools import Tool


DEFAULT_PROMPTS = {
    'transfer': '请计算 1234 × 5678 再加 90，结果是多少？',
    'sequential': '写一篇关于 AI Agent 最新趋势的文章。',
    'parallel': '评估我的 AI 教育平台创业想法。',
    'loop': '为一款面向小学生的 AI 数学辅导 App 写一段营销文案。',
    'composite': '写一份关于 AI Agent 市场的分析报告。',
    'agent-tool': '查询 LangGraph（langchain-ai/langgraph）、CrewAI（crewAIInc/crewAI）、'
                  'AutoGen（microsoft/autogen）的 GitHub Star 数，并用一个 Python 脚本比较它们。',
}
PASS_SCORE = 85
TEXT = {'type': 'string'}


def normalize_repo(value):
    if not isinstance(value, str):
        raise ValueError('仓库名必须是字符串。')
    name = re.sub(r'^(?:https?://)?github\.com/', '', value.strip().rstrip('/'), flags=re.IGNORECASE)
    parts = name.split('/')
    if len(parts) != 2 or any(not re.fullmatch(r'[A-Za-z0-9_.-]+', part) or part in {'.', '..'} for part in parts):
        raise ValueError('仓库名请使用 owner/repo 或 GitHub 仓库链接。')
    return name


def github_stars(repos):
    if not isinstance(repos, list) or not repos:
        raise ValueError('repos 必须是非空的 GitHub 仓库列表。')
    headers = {'Accept': 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28',
               'User-Agent': 'python-agent-port/ep14'}
    if token := os.getenv('GITHUB_TOKEN'):
        headers['Authorization'] = f'Bearer {token}'
    results = []
    for raw in repos:
        repo = raw
        try:
            repo = normalize_repo(raw)
            row = request_json(f'https://api.github.com/repos/{repo}', headers=headers, timeout=15)
            if not isinstance(row, dict) or type(row.get('stargazers_count')) is not int:
                raise ValueError('GitHub 响应缺少有效的 Star 数。')
            result = {'repo': repo, 'full_name': row['full_name'], 'stars': row['stargazers_count'],
                      'archived': row['archived'], 'url': row['html_url']}
        except (ApiError, ValueError, KeyError) as exc:
            hint = '。公开接口受限时可配置 GITHUB_TOKEN' if getattr(exc, 'status', None) in {403, 429} else ''
            result = {'repo': repo, 'error': f'{exc}{hint}'}
        results.append(result)
    return {'queried_at': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'repos': results}


def transfer_workflow():
    toolbox = build_search_toolbox()
    router = AgentNode(
        'router',
        '你是前台调度员。数学和精确计算交给 math，最新资料和来源核对交给 search。'
        '使用 transfer_to_agent 交给一位专家，让专家直接答复。复合问题从需要先做的部分开始。',
        description='前台调度员，负责为问题选择专家。',
    )
    math = AgentNode(
        'math',
        '你是数学专家。用 calculator 完成计算。calculator 一次只做一个运算，需要时分多次调用。'
        '如果用户还需要联网查资料，保留计算工具结果并交给 search。纯数学题直接给出精确答案。',
        {'calculator': toolbox['calculator']}, max_steps=5, description='处理算术、换算和精确计算。',
    )
    search = AgentNode(
        'search',
        '你是检索专家。用 web_search 核对资料，引用工具实际返回的来源链接。'
        '对话中如果已有数学专家的计算结果，最终答复也要保留它。资料不足时如实说明。',
        {'web_search': toolbox['web_search']}, max_steps=5, description='处理需要联网查证的事实和资料。',
    )
    router.set_sub_agents(math, search)
    return router


def perspectives(*, use_research=False):
    angles = (('optimist', '机会与潜力'), ('pessimist', '风险与不足'), ('realist', '实际可行性'))
    source = '使用上游研究员的资料。' if use_research else ''
    nodes = tuple(AgentNode(name, f'请用中文分析用户的问题，重点关注{angle}，最多五个要点。{source}')
                  for name, angle in angles)
    return ParallelWorkflow('perspectives', nodes)


def review(content, score, feedback):
    if type(score) is not int or not 0 <= score <= 100:
        raise ValueError('score 需为 0 到 100 的整数。')
    if not all(isinstance(value, str) and value.strip() for value in (content, feedback)):
        raise ValueError('content 和 feedback 需为非空文本。')
    return {'content': content, 'score': score, 'feedback': feedback}


def revision_workflow(*, report=False):
    subject = '市场分析报告' if report else '营销文案'
    evidence = '综合研究员和三位分析师的材料，引用已有来源。' if report else ''
    writer = AgentNode(
        'writer', f'请用中文撰写用户要求的{subject}。{evidence}如果已经有评审意见，据最新反馈修改。只输出正文。',
    )
    rubric = '忠于资料、结构、清晰度' if report else '清晰度、说服力、语法'
    final = Tool('final_answer', '提交当前正文原文、评分和改进意见。',
                 object_schema({'content': TEXT, 'score': {'type': 'integer', 'minimum': 0, 'maximum': 100},
                                'feedback': TEXT}), review)
    reviewer = AgentNode(
        'reviewer', f'用中文评审写作者的最新{subject}。根据{rubric}评分，满分 100，取各项平均值并四舍五入。'
        f'达到 {PASS_SCORE} 表示通过。用 final_answer 提交评审的正文原文 content、整数 score 和具体建议 feedback。',
        final_tool=final,
    )
    return LoopWorkflow('revision', (writer, reviewer), 3 if report else 4,
                        stop_condition=lambda result, _: result.output['score'] >= PASS_SCORE)


def research_workflow(mode, options, tools):
    # Downstream nodes receive research through the shared history.
    researcher = AgentNode(
        'researcher', '搜索主题的近期资料，用中文输出要点和对应的来源链接。避免重复查询。'
        '最多搜索四次，资料不足时说明缺项，只引用工具实际返回的来源。按用户的明确要求可核对本地资料或账目。',
        tools, max_steps=12 if mode == 'composite' else 8,
        after_tool=(search_compressor(options.client, trace=options.trace),),
    )
    editor = AgentNode(
        'editor', '编辑最新一版正文。若最新的评审带有 content 字段，就编辑该字段中的正文。'
        '保持原有事实、来源和结构，修正表达并输出中文定稿。',
    )
    if mode == 'composite':
        return SequentialWorkflow('report_pipeline',
                                  (researcher, perspectives(use_research=True), revision_workflow(report=True), editor))
    writer = AgentNode(
        'writer', '请用中文写一篇约五段的文章。只使用前面研究员的事实和来源链接，保留原出处。',
    )
    return SequentialWorkflow('article', (researcher, writer, editor))


def github_stars_tool():
    return Tool(
        'github_stars', '从 GitHub API 查询一个或多个仓库当前的准确 Star 数。参数为 owner/repo 列表。',
        object_schema({'repos': {'type': 'array', 'items': TEXT, 'minItems': 1}}), github_stars,
    )


def delegation_workflow(options, code_tools, sandbox_instructions):
    stars = github_stars_tool()
    researcher = AgentNode(
        'researcher',
        '一次用 github_stars 查询任务涉及的全部仓库。以工具中的 stars 和 url 为准。'
        '用中文返回框架、仓库、Star 数、来源 URL 四列。遇到错误保留对应仓库并标明查询失败。'
        '如果 API 返回配额错误，立即按失败状态收尾，避免重复请求。'
        'web_search 只用于补充仓库归属，不能用搜索摘要替代 Star 数。',
        {stars.name: stars, 'web_search': build_search_toolbox()['web_search']}, max_steps=6,
        description='查询 GitHub 仓库的精确 Star 数及来源。',
    )
    coder = AgentNode(
        'coder',
        '使用调用者传入的数据，编写一个只依赖 Python 标准库的脚本，输出 Markdown 表格和 ASCII 柱状图。'
        '数据来源仅限研究员的表格。始终离线处理，禁止联网、调用 GitHub API 或安装依赖，'
        '即使协调员的 request 提出这些要求。保留原始 Star 数和缺失项，返回脚本和实际运行输出。'
        '运行工具缺失、拒绝或失败时，返回脚本并说清运行状态。'
        + sandbox_instructions,
        code_tools, max_steps=8, description='将传入的数据变成可运行脚本和 ASCII 柱状图。',
        after_tool=(ep13.code_result_status,),
    )
    coordinator_tools = {node.name: agent_tool(node, options) for node in (researcher, coder)}
    return AgentNode(
        'coordinator',
        '你负责组织调研与编码。先把任务交给 researcher 一次。收到数据后，将其完整表格放进 coder 的 request，'
        '让它生成 Markdown 表格、ASCII 柱状图和 Python 脚本。给用户汇总这些内容和数据来源。'
        '如果 GitHub 配额不足，保留缺失项并交给 coder 离线展示查询状态，缺失的数字不画柱子。'
        'coder 只处理已经取得的数据，交给它的任务不得要求重新查 GitHub 或生成联网取数脚本。'
        '如实区分真实运行输出、执行失败和只有脚本的情况。不要自行编造 Star 数。',
        coordinator_tools, max_steps=8,
    )


def run_demo(client, mode, prompt, *, trace=False, max_steps=None, confirm=confirm_pending, root='.'):
    options = RunOptions(client, trace, max_steps, confirm)
    context = WorkflowContext()
    add_user_input(context, prompt if prompt is not None else DEFAULT_PROMPTS[mode])
    if mode == 'agent-tool':
        settings = ep13.settings_from()
        tool_scope = ep13.open_tools(settings) if settings is not None else nullcontext(({}, ''))
        with tool_scope as (tools, instructions):
            return delegation_workflow(options, tools, instructions).execute(context, options)
    if mode == 'transfer':
        workflow = transfer_workflow()
    elif mode == 'parallel':
        workflow = perspectives()
    elif mode == 'loop':
        workflow = revision_workflow()
    else:
        with ExitStack() as stack:
            tools = build_search_toolbox() | FileExplorer(root, client).toolbox()
            if mode == 'sequential':
                tools.update(ep12.build_process_tools())
            try:
                tools.update(open_expense_toolbox(stack))
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                print(f'MCP 暂不可用：{exc}', file=sys.stderr)
            for name in CONFIRMED_TOOLS.intersection(tools):
                tools[name] = replace(tools[name], requires_confirmation=True)
            researcher = research_workflow(mode, options, tools)
            return researcher.execute(context, replace(options, review_reply=review_current_turn()))
    return workflow.execute(context, options)


def print_result(result, trace=False):
    print(json.dumps(result.output, ensure_ascii=False, indent=2) if isinstance(result.output, dict) else result.output)
    if result.context.transfer_history:
        names = [result.context.transfer_history[0].split(' -> ')[0]]
        names.extend(hop.split(' -> ')[1] for hop in result.context.transfer_history)
        print(f'\n交接路径：{" -> ".join(names)}')
    if trace:
        print(json.dumps(result.context.to_dict(), ensure_ascii=False, indent=2))
