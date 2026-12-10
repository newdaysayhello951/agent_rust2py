from .ep07 import Agent
from .ep08 import build_search_toolbox, search_compressor
from .llm import object_schema
from .tools import Tool


TASK_MARKERS = {'pending': '[ ] {}', 'in_progress': '[>] **{}**', 'completed': '[x] ~~{}~~'}
DEFAULT_RESEARCH_PROMPT = '研究量子计算领域近期的重要进展，重点关注纠错，给出简明总结。'
RESEARCH_INSTRUCTIONS = (
    '你是一个研究助手，用中文回答。复杂任务可用 create_tasks 列出步骤和更新进度。'
    '第一步先调用 get_wikipedia_page 查询背景。它报错时，用 reflection 简短记录实际错误和替代方案，'
    '把 need_replan 设为 true。此时先用 create_tasks 提交完整的更新计划，再调用 web_search。不要重试已失败的维基工具。'
    '每完成两三次搜索，或遇到来源冲突时，用 reflection 记录已核实的结果和缺少的资料。'
    '最后单独调用 reflection 做一次自检，再调用 final_answer(text=...) 提交最终答案。'
    '引用工具实际返回的来源链接。步数不够或搜索结果不足时，基于已有资料答复并明确缺少的内容。'
)


def create_tasks(tasks):
    if not isinstance(tasks, list):
        raise ValueError('tasks 必须是任务列表。')
    lines = []
    for task in tasks:
        if not isinstance(task, dict) or set(task) != {'content', 'status'}:
            raise ValueError('每个任务都需要 content 和 status。')
        content, status = task['content'], task['status']
        if not isinstance(content, str) or not isinstance(status, str) or status not in TASK_MARKERS:
            raise ValueError('任务需要文本，状态必须是 pending、in_progress 或 completed。')
        lines.append(TASK_MARKERS[status].format(content))
    return '\n'.join(lines)


def reflection(analysis, need_replan=False):
    if not isinstance(analysis, str) or type(need_replan) is not bool:
        raise ValueError('analysis 必须是文本，need_replan 必须是布尔值。')
    prefix = 'Reflection recorded (REPLAN NEEDED)' if need_replan else 'Reflection recorded'
    return f'{prefix}: {analysis}'


def record_reflection(context, analysis, need_replan=False):
    result = reflection(analysis, need_replan)
    if need_replan:
        context.required_tool = 'create_tasks'
    return result


def update_tasks(context, tasks):
    result = create_tasks(tasks)
    if context.required_tool == 'create_tasks':
        if not tasks or not any(task['content'].strip() for task in tasks):
            raise ValueError('重新计划时请提交至少一项有内容的任务。')
        context.required_tool = None
    return result


def build_process_tools():
    task = object_schema({'content': {'type': 'string'},
                          'status': {'type': 'string', 'enum': list(TASK_MARKERS)}})
    tools = [
        Tool('create_tasks', 'For complex work, send the entire plan with updated statuses when progress changes.',
             object_schema({'tasks': {'type': 'array', 'items': task}}), update_tasks, accepts_context=True),
        Tool('reflection', 'Record a brief progress check, tool error and fallback, or final evidence check. '
                           'If need_replan is true, submit an updated plan with create_tasks before continuing.',
             object_schema({'analysis': {'type': 'string'}, 'need_replan': {'type': 'boolean', 'default': False}},
                           required=['analysis']), record_reflection, accepts_context=True),
    ]
    return {tool.name: tool for tool in tools}


def unavailable_wikipedia(title):
    if not isinstance(title, str):
        raise ValueError('title 必须是文本。')
    raise ValueError('Wikipedia service is temporarily unavailable')


def final_answer(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('最终答案必须是非空文本。')
    return text


def run_research(client, prompt, *, trace=False, max_steps=10, before_llm=()):
    wikipedia = Tool('get_wikipedia_page', 'Get a Wikipedia page by title in the research demonstration.',
                     object_schema({'title': {'type': 'string'}}), unavailable_wikipedia)
    final_tool = Tool('final_answer', 'Submit the final answer after checking the evidence.',
                      object_schema({'text': {'type': 'string'}}), final_answer)
    toolbox = build_search_toolbox() | build_process_tools() | {wikipedia.name: wikipedia}
    agent = Agent(client, toolbox, instructions=RESEARCH_INSTRUCTIONS, max_steps=max_steps,
                  before_llm=before_llm, after_tool=(search_compressor(client, trace=trace),), ordered_tools=True)
    return agent.run(prompt, trace=trace, final_tool=final_tool)
