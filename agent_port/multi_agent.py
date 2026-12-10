import json
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field, replace
from uuid import uuid4

from .ep07 import Agent, AgentResult, ExecutionContext
from .http import ApiError
from .llm import object_schema
from .tools import Tool


TRANSFER_TOOL = 'transfer_to_agent'
MAX_TRANSFERS = 8


@dataclass
class WorkflowContext(ExecutionContext):
    session_id: str = field(default_factory=lambda: str(uuid4()))
    pending_transfer: str | None = field(default=None, repr=False)
    transfer_history: list[str] = field(default_factory=list)
    rounds: list[dict] = field(default_factory=list)
    delegations: list[dict] = field(default_factory=list)
    in_parallel: bool = field(default=False, repr=False)

    def to_dict(self):
        return {**super().to_dict(), 'session_id': self.session_id, 'transfer_history': self.transfer_history,
                'rounds': self.rounds, 'delegations': self.delegations}


@dataclass(frozen=True)
class RunOptions:
    client: object
    trace: bool = False
    max_steps: int | None = None
    confirm: Callable | None = None
    before_llm: tuple = ()
    review_reply: Callable | None = None
    batch_confirmations: bool = False


@dataclass(eq=False)
class AgentNode:
    name: str
    instructions: str
    tools: dict[str, Tool] = field(default_factory=dict)
    max_steps: int = 3
    description: str = ''
    final_tool: Tool | None = None
    after_tool: tuple = ()
    disallow_transfer_to_peers: bool = False
    parent: 'AgentNode | None' = field(default=None, init=False, repr=False)
    children: 'tuple[AgentNode, ...]' = field(default=(), init=False, repr=False)

    def set_sub_agents(self, *children):
        def check_names(node, names):
            if node.name in names:
                raise ValueError(f'Agent 树中的名称重复：{node.name}。')
            names.add(node.name)
            for child in node.children:
                check_names(child, names)

        if self.children:
            raise ValueError(f'{self.name} 已有子 Agent。')
        root = self
        while root.parent is not None:
            root = root.parent
        names = set()
        check_names(root, names)
        for child in children:
            if child.parent is not None:
                raise ValueError(f'{child.name} 已有父 Agent。')
            check_names(child, names)
        self.children = children
        for child in children:
            child.parent = self

    def transfer_targets(self):
        targets = list(self.children)
        if self.parent is not None:
            targets.append(self.parent)
            if not self.disallow_transfer_to_peers:
                targets.extend(sibling for sibling in self.parent.children if sibling is not self)
        return {agent.name: agent for agent in targets}

    def transfer_tool(self, targets):
        def request_transfer(context, agent_name):
            if not isinstance(agent_name, str) or agent_name not in targets:
                raise ValueError(f'可交接的 Agent 为 {", ".join(targets)}。')
            if context.pending_transfer is not None:
                return {'target': context.pending_transfer, 'ignored': agent_name}
            if len(context.transfer_history) >= MAX_TRANSFERS:
                raise ValueError(f'已达到 {MAX_TRANSFERS} 次交接上限。')
            context.pending_transfer = agent_name
            return {'target': agent_name}

        descriptions = '；'.join(f'{name}：{target.description}' for name, target in targets.items())
        return Tool(TRANSFER_TOOL, f'将当前对话交给另一个 Agent。可选专家为 {descriptions}。',
                    object_schema({'agent_name': {'type': 'string', 'enum': list(targets)}}),
                    request_transfer, accepts_context=True)

    def execute(self, context, options):
        active = self
        while True:
            context.instructions = active.instructions
            context.current_step = 0
            context.final_result = None
            context.pending_transfer = None
            toolbox = active.tools
            targets = active.transfer_targets()
            stop = None
            if targets:
                toolbox = toolbox | {TRANSFER_TOOL: active.transfer_tool(targets)}
                stop = lambda ctx: ctx.pending_transfer is not None
            if options.trace:
                print(f'[Agent] {active.name}', file=sys.stderr)
            agent = Agent(options.client, toolbox, name=active.name, max_steps=options.max_steps or active.max_steps,
                          after_tool=active.after_tool, before_llm=options.before_llm, ordered_tools=True,
                          stop_after_tools=stop, batch_confirmations=options.batch_confirmations)
            result = agent.run(None, context=context, trace=options.trace,
                               final_tool=active.final_tool, confirm=options.confirm, review_reply=options.review_reply)
            if context.pending_transfer is None:
                return result
            target = targets[context.pending_transfer]
            hop = f'{active.name} -> {target.name}'
            context.transfer_history.append(hop)
            if options.trace:
                print(f'[交接] {hop}', file=sys.stderr)
            active = target


@dataclass
class SequentialWorkflow:
    name: str
    nodes: tuple

    def __post_init__(self):
        if not self.nodes:
            raise ValueError(f'{self.name} 至少需要一个节点。')

    def execute(self, context, options):
        for node in self.nodes:
            result = node.execute(context, options)
            context = result.context
        return result


def reject_parallel_confirmation(pending):
    raise ApiError(f'并行分支内无法确认工具 {pending[0].name}。')


@dataclass
class ParallelWorkflow:
    name: str
    nodes: tuple

    def __post_init__(self):
        if not self.nodes:
            raise ValueError(f'{self.name} 至少需要一个分支。')

    def execute(self, context, options):
        event_start = len(context.events)
        hop_start = len(context.transfer_history)
        round_start = len(context.rounds)
        delegation_start = len(context.delegations)
        base_usage = context.usage.copy()
        branches = [deepcopy(context) for _ in self.nodes]
        for branch in branches:
            branch.in_parallel = True
        branch_options = replace(options, confirm=reject_parallel_confirmation)
        with ThreadPoolExecutor(max_workers=len(self.nodes), thread_name_prefix=self.name) as pool:
            futures = [pool.submit(node.execute, branch, branch_options)
                       for node, branch in zip(self.nodes, branches)]
            results = [future.result() for future in futures]
        sections = []
        for node, result in zip(self.nodes, results):
            branch = result.context
            context.events.extend(branch.events[event_start:])
            context.transfer_history.extend(branch.transfer_history[hop_start:])
            context.rounds.extend(branch.rounds[round_start:])
            context.delegations.extend(branch.delegations[delegation_start:])
            context.record_usage({key: value - base_usage.get(key, 0) for key, value in branch.usage.items()})
            text = result.output if isinstance(result.output, str) else json.dumps(result.output, ensure_ascii=False)
            sections.append(f'[{node.name}]\n{text}')
        context.final_result = '\n\n'.join(sections)
        return AgentResult(context.final_result, context)


@dataclass
class LoopWorkflow:
    name: str
    nodes: tuple
    max_iterations: int
    stop_condition: Callable[[AgentResult, int], bool] | None = None

    def __post_init__(self):
        if not self.nodes or self.max_iterations < 1:
            raise ValueError(f'{self.name} 需要节点和大于零的轮数上限。')

    def execute(self, context, options):
        workflow = SequentialWorkflow(self.name, self.nodes)
        for iteration in range(1, self.max_iterations + 1):
            result = workflow.execute(context, options)
            context = result.context
            stop = bool(self.stop_condition and self.stop_condition(result, iteration))
            status = 'condition_met' if stop else 'max_iterations' if iteration == self.max_iterations else 'continue'
            record = {'workflow': self.name, 'iteration': iteration, 'status': status}
            if isinstance(result.output, dict) and 'score' in result.output:
                record['score'] = result.output['score']
            context.rounds.append(record)
            if options.trace:
                print(f'[循环] {record}', file=sys.stderr)
            if stop:
                break
        return result


def add_user_input(context, prompt):
    context.add_event('user', [{'type': 'message', 'role': 'user', 'content': prompt}])


def agent_tool(node, options, *, input_schema=None, requires_confirmation=False):
    parameters = input_schema if input_schema is not None else object_schema({'request': {'type': 'string'}})

    def delegate(parent, **arguments):
        request = arguments.get('request') if input_schema is None else json.dumps(arguments, ensure_ascii=False)
        if not isinstance(request, str) or not request.strip():
            raise ValueError(f'{node.name} 需要非空的 request 文本。')
        child = WorkflowContext(in_parallel=parent.in_parallel)
        add_user_input(child, request)
        child_options = replace(options, confirm=reject_parallel_confirmation) if child.in_parallel else options
        try:
            return node.execute(child, child_options).output
        except RuntimeError as exc:
            raise ApiError(f'{node.name} 执行失败：{exc}') from exc
        finally:
            parent.record_usage(child.usage)
            parent.delegations.append({'agent': node.name, 'context': child.to_dict()})

    return Tool(node.name, node.description or f'把任务委派给 {node.name}。', parameters, delegate,
                accepts_context=True, requires_confirmation=requires_confirmation)
