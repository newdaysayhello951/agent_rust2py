import json
import sys
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date
from time import time
from uuid import uuid4

from .ep05 import SYSTEM, assistant_tool_message, run_tool_call, tool_call_id
from .ep06 import EXPENSE_SYSTEM, connect_expenses, expense_reply_review
from .http import ApiError
from .tools import build_toolbox


@dataclass(frozen=True)
class Event:
    execution_id: str
    author: str
    content: list
    id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: int = field(default_factory=lambda: int(time()))
    assistant_message: dict | None = field(default=None, repr=False)

    def to_dict(self):
        return {'id': self.id, 'execution_id': self.execution_id, 'timestamp': self.timestamp,
                'author': self.author, 'content': self.content}


@dataclass
class ExecutionContext:
    instructions: str | None = field(default=None, repr=False)
    execution_id: str = field(default_factory=lambda: str(uuid4()))
    events: list[Event] = field(default_factory=list)
    current_step: int = 0
    state: dict = field(default_factory=dict)
    final_result: str | dict | None = None
    usage: dict = field(default_factory=dict, repr=False)
    required_tool: str | None = None

    def add_event(self, author, content, *, assistant_message=None):
        self.events.append(Event(self.execution_id, author, content, assistant_message=assistant_message))

    def record_usage(self, usage):
        for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
            value = usage.get(key)
            if type(value) is int:
                self.usage[key] = self.usage.get(key, 0) + value

    def to_dict(self):
        result = {'execution_id': self.execution_id, 'current_step': self.current_step, 'state': self.state,
                  'final_result': self.final_result, 'events': [event.to_dict() for event in self.events]}
        if self.usage:
            result['usage'] = self.usage
        return result


@dataclass(frozen=True)
class AgentResult:
    output: str | dict | None
    context: ExecutionContext


@dataclass(frozen=True)
class PendingToolCall:
    tool_call_id: str
    name: str
    arguments: dict


class Agent:
    def __init__(self, client, toolbox, *, instructions=None, max_steps=10, before_tool=(), after_tool=(),
                 before_llm=(), ordered_tools=False, name=None, stop_after_tools=None, batch_confirmations=False):
        if max_steps < 1:
            raise ValueError('Agent 步数上限必须大于零。')
        self.client = client
        self.toolbox = toolbox
        self.instructions = instructions
        self.max_steps = max_steps
        self.before_tool = tuple(before_tool)
        self.after_tool = tuple(after_tool)
        self.before_llm = tuple(before_llm)
        self.ordered_tools = ordered_tools
        self.name = name
        self.stop_after_tools = stop_after_tools
        self.batch_confirmations = batch_confirmations

    @staticmethod
    def build_messages(context):
        messages = [{'role': 'system', 'content': context.instructions}] if context.instructions else []
        for event in context.events:
            if event.assistant_message is not None:
                # Preserve the provider's tool call group and DeepSeek's reasoning_content for the next request.
                messages.append(event.assistant_message)
                continue
            for item in event.content:
                if item['type'] == 'message':
                    messages.append({'role': item['role'], 'content': item['content']})
                elif item['type'] == 'tool_result':
                    messages.append({'role': 'tool', 'tool_call_id': item['tool_call_id'], 'content': item['content']})
        return messages

    @staticmethod
    def tool_result(request, status, content):
        return {'type': 'tool_result', 'tool_call_id': request['tool_call_id'],
                'name': request['name'], 'status': status, 'content': content}

    def execute_call(self, context, call, request, *, toolbox, trace):
        if context.required_tool and request['name'] != context.required_tool:
            return self.rejected_call(request, f'请先成功调用 {context.required_tool} 再继续。', trace)
        for callback in self.before_tool:
            denial = callback(context, request)
            if denial is not None:
                return self.rejected_call(request, denial, trace)

        content, status = run_tool_call(toolbox, call, trace=trace, context=context)
        for callback in self.after_tool:
            replacement = callback(context, request, status, content)
            if replacement is not None:
                status, content = replacement
        return self.tool_result(request, status, content)

    def rejected_call(self, request, reason, trace):
        content = json.dumps({'error': reason}, ensure_ascii=False)
        if trace:
            print(f'[工具结果] {content}', file=sys.stderr)
        return self.tool_result(request, 'error', content)

    def act(self, context, message, calls, *, toolbox, trace):
        requests = []
        for call in calls:
            call_id = tool_call_id(call)
            function = call.get('function')
            function = function if isinstance(function, dict) else {}
            try:
                arguments = json.loads(function.get('arguments'))
            except (TypeError, ValueError):
                arguments = None
            requests.append({'type': 'tool_call', 'tool_call_id': call_id,
                             'name': function.get('name'), 'arguments': arguments})

        context.add_event(self.name or 'agent', requests, assistant_message=assistant_tool_message(message, calls))
        results = [None] * len(requests)
        pending = []
        try:
            if self.batch_confirmations:
                items = [self.confirmation_item(request, toolbox) for request in requests]
                batch = tuple(item for item in items if item is not None)
                approvals = (yield batch) if batch else {}
                for index, (call, request, item) in enumerate(zip(calls, requests, items)):
                    if item is None:
                        results[index] = self.execute_call(context, call, request, toolbox=toolbox, trace=trace)
                    else:
                        results[index] = self.confirmed_call(context, call, request, approvals,
                                                             toolbox=toolbox, trace=trace)
                return results
            for index, (call, request) in enumerate(zip(calls, requests)):
                item = self.confirmation_item(request, toolbox)
                if item is not None and (context.required_tool is None or request['name'] == context.required_tool):
                    if self.ordered_tools:
                        confirmations = yield (item,)
                        results[index] = self.confirmed_call(context, call, request, confirmations,
                                                             toolbox=toolbox, trace=trace)
                    else:
                        pending.append((index, item))
                else:
                    results[index] = self.execute_call(context, call, request, toolbox=toolbox, trace=trace)
            if pending:
                confirmations = yield tuple(item for _, item in pending)
                for index, item in pending:
                    request = requests[index]
                    results[index] = self.confirmed_call(context, calls[index], request, confirmations,
                                                         toolbox=toolbox, trace=trace)
        finally:
            # A closed or interrupted turn still needs a result for every model tool call.
            for index, result in enumerate(results):
                if result is None:
                    results[index] = self.rejected_call(requests[index], '工具调用已中断。', trace)
            context.add_event(self.name or 'tool', results)
        return results

    @staticmethod
    def confirmation_item(request, toolbox):
        tool = toolbox.get(request['name'])
        if tool is not None and tool.requires_confirmation and isinstance(request['arguments'], dict):
            return PendingToolCall(request['tool_call_id'], request['name'], deepcopy(request['arguments']))
        return None

    def confirmed_call(self, context, call, request, confirmations, *, toolbox, trace):
        if confirmations is not None and confirmations.get(request['tool_call_id']) is True:
            return self.execute_call(context, call, request, toolbox=toolbox, trace=trace)
        operation = '删除' if request['name'] in {'delete_expense', 'delete_file'} else '工具'
        return self.rejected_call(request, f'用户未确认这次{operation}操作。', trace)

    def run(self, prompt, *, trace=False, review_reply=None, final_tool=None, context=None, confirm=None):
        turn = self.run_steps(prompt, trace=trace, review_reply=review_reply, final_tool=final_tool, context=context)
        try:
            pending = next(turn)
            while True:
                pending = turn.send(confirm(pending) if confirm else {})
        except StopIteration as finished:
            return finished.value
        finally:
            turn.close()

    def run_steps(self, prompt, *, trace=False, review_reply=None, final_tool=None, context=None):
        if context is None:
            context = ExecutionContext(instructions=self.instructions)
        if prompt is not None:
            context.add_event('user', [{'type': 'message', 'role': 'user', 'content': prompt}])
        toolbox = self.toolbox
        if final_tool is not None:
            toolbox = toolbox | {final_tool.name: final_tool}
            context.instructions = f'{context.instructions or ""}\n任务完成后调用 {final_tool.name} 提交结构化答案。'
        definitions = [tool.definition() for tool in toolbox.values()]

        for step in range(self.max_steps):
            history = self.build_messages(context)
            messages = history
            if self.before_llm:
                messages = deepcopy(history)
                for callback in self.before_llm:
                    callback(context, messages)
            step_definitions = definitions
            if context.required_tool:
                notice = f'上一步要求重新计划。现在必须先调用 {context.required_tool} 提交完整的更新计划。'
                if messages[0]['role'] == 'system':
                    system = {**messages[0], 'content': f"{messages[0]['content']}\n{notice}"}
                    messages = [system, *messages[1:]]
                else:
                    messages = [{'role': 'system', 'content': notice}, *messages]
                step_definitions = [toolbox[context.required_tool].definition()]
            message, usage = self.client.complete(messages, tools=step_definitions)
            if self.before_llm or self.name:
                context.record_usage(usage)
            can_continue = step + 1 < self.max_steps
            calls = message.get('tool_calls') or []
            if calls:
                final_call = None
                if final_tool is not None:
                    final_call = next((call for call in calls
                                       if (call.get('function') or {}).get('name') == final_tool.name), None)
                if not can_continue and final_call is None and self.stop_after_tools is None:
                    break
                batch = calls
                if final_call is not None:
                    batch = calls[:calls.index(final_call) + 1] if self.ordered_tools else [final_call]
                results = yield from self.act(context, message, batch, toolbox=toolbox, trace=trace)
                if self.stop_after_tools is not None and self.stop_after_tools(context):
                    context.current_step += 1
                    return AgentResult(None, context)
                if final_call is not None and results[-1]['status'] == 'success':
                    output = json.loads(results[-1]['content'])
                    context.final_result = output
                    return AgentResult(output, context)
                context.current_step += 1
                continue

            if final_tool is not None or context.required_tool:
                continue
            content = message.get('content')
            if not isinstance(content, str) or not content.strip():
                raise ApiError('模型没有返回可显示的回复。')
            if review_reply is not None:
                content = review_reply(content, history, can_retry=can_continue)
                if content is None:
                    context.instructions = history[0]['content']
                    continue

            context.final_result = content
            context.add_event(self.name or 'agent', [{'type': 'message', 'role': 'assistant', 'content': content}])
            return AgentResult(content, context)

        if context.required_tool:
            raise RuntimeError(f'Agent 达到 {self.max_steps} 步上限，仍需调用 {context.required_tool} 完成重新计划。')
        raise RuntimeError(f'Agent 达到 {self.max_steps} 步上限，尚未得到最终答案。')


def run_agent(client, prompt, *, trace=False, max_steps=8):
    instructions = f'今天是 {date.today().isoformat()}。{SYSTEM}{EXPENSE_SYSTEM}'
    with connect_expenses() as mcp:
        toolbox = build_toolbox() | mcp.toolbox()
        agent = Agent(client, toolbox, instructions=instructions, max_steps=max_steps)
        return agent.run(prompt, trace=trace, review_reply=expense_reply_review())
