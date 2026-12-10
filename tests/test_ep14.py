import json
import os
import unittest
from threading import Barrier
from unittest.mock import patch

from agent_port import ep14
from agent_port.__main__ import parse_args
from agent_port.http import ApiError
from agent_port.multi_agent import (AgentNode, ParallelWorkflow, RunOptions, WorkflowContext,
                                    add_user_input, agent_tool)
from agent_port.tools import Tool


def call(name, call_id, **arguments):
    return {'id': call_id, 'type': 'function',
            'function': {'name': name, 'arguments': json.dumps(arguments, ensure_ascii=False)}}


class ScriptedClient:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def complete(self, messages, *, tools):
        self.requests.append((messages, tools))
        response = next(self.responses)
        return ({'content': response} if isinstance(response, str) else {'tool_calls': list(response)}), {}


class Episode14Tests(unittest.TestCase):
    def test_cli_exposes_six_modes_and_defaults_to_transfer(self):
        self.assertEqual(parse_args(['ep14']).action, 'transfer')
        for mode in ep14.DEFAULT_PROMPTS:
            self.assertEqual(parse_args(['ep14', mode, 'custom', '--max-steps', '7']).prompt, 'custom')

    def test_transfer_shares_history_waits_for_tool_results_and_keeps_first_target(self):
        client = ScriptedClient(
            (call('transfer_to_agent', 'first', agent_name='math'),
             call('transfer_to_agent', 'ignored', agent_name='search')),
            (call('calculator', 'calc', operator='multiply', first_number=7, second_number=8),
             call('transfer_to_agent', 'second', agent_name='search')),
            '检索结果，先前计算结果为 56。',
        )
        result = ep14.run_demo(client, 'transfer', '请先计算 7 × 8，再查资料。')
        self.assertEqual(result.context.transfer_history, ['router -> math', 'math -> search'])
        self.assertIn('56', result.output)
        messages, tools = client.requests[2]
        tool_results = {message['tool_call_id']: json.loads(message['content'])
                        for message in messages if message['role'] == 'tool'}
        self.assertEqual(tool_results['ignored'], {'target': 'math', 'ignored': 'search'})
        self.assertEqual(tool_results['calc'], 56)
        self.assertEqual(tool_results['second'], {'target': 'search'})
        self.assertEqual(sum(message['role'] == 'user' for message in messages), 1)
        self.assertEqual({tool['function']['name'] for tool in tools}, {'web_search', 'transfer_to_agent'})
        self.assertEqual(result.context.events[-1].author, 'search')

    def test_parallel_really_runs_concurrently_and_does_not_mix_branch_histories(self):
        barrier = Barrier(3, timeout=3)
        prefixes = []

        class Client:
            def complete(self, messages, *, tools):
                prefixes.append(messages)
                barrier.wait()
                return {'content': messages[0]['content']}, {'total_tokens': 3}

        context = WorkflowContext()
        add_user_input(context, '同一个问题')
        context.usage['total_tokens'] = 10
        nodes = tuple(AgentNode(name, name) for name in ('one', 'two', 'three'))
        result = ParallelWorkflow('check', nodes).execute(context, RunOptions(Client()))
        self.assertTrue(all(len(messages) == 2 and messages[1]['content'] == '同一个问题' for messages in prefixes))
        self.assertEqual([event.author for event in result.context.events], ['user', 'one', 'two', 'three'])
        self.assertEqual(result.output, '[one]\none\n\n[two]\ntwo\n\n[three]\nthree')
        self.assertEqual(result.context.usage['total_tokens'], 19)

    def test_loop_carries_feedback_until_pass_and_has_a_round_cap(self):
        prompt = '写一份短文'
        client = ScriptedClient(
            '第一版', (call('final_answer', 'r1', content='第一版', score=83, feedback='加细节'),),
            '第二版', (call('final_answer', 'r2', content='第二版', score=87, feedback='通过'),),
        )
        result = ep14.run_demo(client, 'loop', prompt)
        self.assertEqual(result.output['content'], '第二版')
        self.assertEqual([row['status'] for row in result.context.rounds], ['continue', 'condition_met'])
        messages, _ = client.requests[2]
        self.assertTrue(any('加细节' in (message.get('content') or '') for message in messages))

        all_low = ScriptedClient(*[item for i in range(4) for item in
                                  (f'第{i}版', (call('final_answer', f'low{i}', content=f'第{i}版',
                                                    score=80, feedback='再改'),))])
        capped = ep14.run_demo(all_low, 'loop', prompt)
        self.assertEqual(capped.context.rounds[-1]['status'], 'max_iterations')
        self.assertEqual(len(capped.context.rounds), 4)

    @patch('agent_port.ep14.open_expense_toolbox', return_value={})
    def test_sequential_research_tools_and_results_are_shared_in_order(self, _mcp):
        client = ScriptedClient(
            (call('calculator', 'evidence', operator='multiply', first_number=6, second_number=7),),
            '研究员发现结果是 42。', '包含 42 的草稿。', '编辑的定稿。',
        )
        result = ep14.run_demo(client, 'sequential', '整理结果')
        self.assertEqual(result.output, '编辑的定稿。')
        initial_tools = {tool['function']['name'] for tool in client.requests[0][1]}
        self.assertTrue({'web_search', 'read_file', 'create_tasks'}.issubset(initial_tools))
        writer_messages, writer_tools = client.requests[2]
        self.assertEqual(writer_tools, [])
        self.assertIn('42', [message['content'] for message in writer_messages if message['role'] == 'tool'])
        self.assertEqual(result.context.events[-1].author, 'editor')

    def test_composite_combines_research_parallel_revision_and_editor(self):
        class Client:
            def complete(self, messages, *, tools):
                instruction = messages[0]['content']
                history = [message['content'] for message in messages[1:] if message['role'] == 'assistant'
                           and message.get('content')]
                if instruction.startswith('搜索主题'):
                    return {'content': '研究记录'}, {}
                if instruction.startswith('请用中文分析'):
                    self.require(has_research='研究记录' in history)
                    return {'content': instruction}, {}
                if instruction.startswith('请用中文撰写'):
                    self.require(has_all=all(any(angle in text for text in history)
                                             for angle in ('机会与潜力', '风险与不足', '实际可行性')))
                    return {'content': '报告草稿'}, {}
                if instruction.startswith('用中文评审'):
                    return {'tool_calls': [call('final_answer', 'review', content='报告草稿', score=90,
                                                feedback='通过')]}, {}
                self.require(has_report='报告草稿' in history)
                return {'content': '报告定稿'}, {}

            @staticmethod
            def require(**checks):
                if not all(checks.values()):
                    raise AssertionError(checks)

        result = ep14.run_demo(Client(), 'composite', '做一份市场分析')
        self.assertEqual(result.output, '报告定稿')
        self.assertEqual(result.context.events[-1].author, 'editor')

    def test_agent_tool_returns_output_with_private_child_history(self):
        client = ScriptedClient(
            (call('researcher', 'parent-call', request='调查子任务'),),
            '子任务完成',
            '协调员最终答复',
        )
        options = RunOptions(client)
        child = AgentNode('researcher', '子 Agent 的说明')
        coordinator = AgentNode('coordinator', '协调员的说明', {'researcher': agent_tool(child, options)})
        parent = WorkflowContext()
        add_user_input(parent, '父会话需求')
        result = coordinator.execute(parent, options)
        child_messages = client.requests[1][0]
        self.assertEqual([message['content'] for message in child_messages], ['子 Agent 的说明', '调查子任务'])
        parent_messages = client.requests[2][0]
        self.assertIn('子任务完成', parent_messages[-1]['content'])
        self.assertFalse(any(message['content'] == '子 Agent 的说明' for message in parent_messages))
        self.assertNotEqual(parent.session_id, result.context.delegations[0]['context']['session_id'])

    def test_agent_tool_keeps_child_confirmation(self):
        actions = []
        client = ScriptedClient(
            (call('coder', 'delegate', request='请执行'),),
            (call('guarded', 'inner'),),
            '按用户要求停止',
            '协调完成',
        )
        options = RunOptions(client, confirm=lambda pending: {pending[0].tool_call_id: False})
        guarded = Tool('guarded', 'guarded operation', {'type': 'object'}, lambda: actions.append(1),
                       requires_confirmation=True)
        coder = AgentNode('coder', '子 Agent', {'guarded': guarded})
        coordinator = AgentNode('coordinator', '协调员', {'coder': agent_tool(coder, options)})
        context = WorkflowContext()
        add_user_input(context, '开始')
        coordinator.execute(context, options)
        self.assertFalse(actions)
        child_messages = client.requests[2][0]
        self.assertIn('用户未确认', child_messages[-1]['content'])

    def test_parallel_delegation_cannot_bypass_confirmation(self):
        actions = []
        client = ScriptedClient(
            (call('coder', 'delegate', request='请执行'),),
            (call('guarded', 'inner'),),
            '并行执行中需要确认',
        )
        options = RunOptions(client, confirm=lambda pending: {'inner': True})
        guarded = Tool('guarded', 'guarded operation', {'type': 'object'}, lambda: actions.append(1),
                       requires_confirmation=True)
        coder = AgentNode('coder', '子 Agent', {'guarded': guarded})
        coordinator = AgentNode('coordinator', '协调员', {'coder': agent_tool(coder, options)})
        context = WorkflowContext()
        add_user_input(context, '开始')
        ParallelWorkflow('confirm_check', (coordinator,)).execute(context, options)
        self.assertFalse(actions)
        self.assertIn('并行分支内无法确认', client.requests[2][0][-1]['content'])

    @patch.dict(os.environ, {'GITHUB_TOKEN': ''})
    @patch('agent_port.ep14.request_json')
    def test_github_tool_uses_exact_counts_and_reports_invalid_items(self, request):
        request.side_effect = [
            {'full_name': 'owner/repo', 'stargazers_count': 42, 'archived': False,
             'html_url': 'https://github.com/owner/repo'},
            ApiError('HTTP 404', 404),
        ]
        result = ep14.github_stars(['https://github.com/owner/repo/', '../sneaky', 'owner/missing'])
        first, invalid, missing = result['repos']
        self.assertEqual(first['stars'], 42)
        self.assertIn('owner/repo', invalid['error'])
        self.assertIn('404', missing['error'])
        self.assertEqual(request.call_count, 2)
        self.assertEqual(request.call_args_list[0].args, ('https://api.github.com/repos/owner/repo',))
        self.assertNotIn('Authorization', request.call_args_list[0].kwargs['headers'])
