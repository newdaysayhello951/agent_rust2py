import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from threading import Thread
from unittest.mock import Mock, patch
from uuid import UUID

from agent_port.__main__ import main
from agent_port.ep07 import Agent, run_agent
from agent_port.expense_api import ExpenseServer
from agent_port.llm import object_schema
from agent_port.tools import Tool, build_toolbox


def tool_call(call_id, name, **arguments):
    return {'id': call_id, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(arguments)}}


class Ep07Tests(unittest.TestCase):
    def test_run_records_a_batch_and_builds_the_next_model_messages(self):
        client = Mock()
        calls = [tool_call('mul', 'calculator', operator='multiply', first_number=17, second_number=23),
                 tool_call('div', 'calculator', operator='divide', first_number=1, second_number=0),
                 tool_call('step', 'read_step')]
        client.complete.side_effect = [
            ({'content': None, 'reasoning_content': 'provider history fixture', 'tool_calls': calls}, {}),
            ({'content': '17 乘以 23 等于 391。'}, {}),
        ]
        tools = build_toolbox()
        tools['read_step'] = Tool('read_step', 'Return the active execution step.', object_schema({}),
                                  lambda context: context.current_step, accepts_context=True)
        agent = Agent(client, tools, instructions='使用工具。')

        result = agent.run('计算 17 乘以 23')

        self.assertEqual(result.output, '17 乘以 23 等于 391。')
        context = result.context
        self.assertEqual(context.current_step, 1)
        self.assertEqual(context.final_result, result.output)
        self.assertEqual([event.author for event in context.events], ['user', 'agent', 'tool', 'agent'])
        self.assertTrue(all(event.execution_id == context.execution_id for event in context.events))
        self.assertEqual(len({UUID(event.id) for event in context.events}), 4)
        self.assertEqual(context.events[1].content[0]['arguments']['first_number'], 17)
        self.assertEqual([item['status'] for item in context.events[2].content], ['success', 'error', 'success'])

        second_request = client.complete.call_args_list[1].args[0]
        self.assertEqual([message['role'] for message in second_request],
                         ['system', 'user', 'assistant', 'tool', 'tool', 'tool'])
        self.assertEqual(second_request[2]['tool_calls'], calls)
        self.assertEqual(second_request[2]['reasoning_content'], 'provider history fixture')
        self.assertEqual([message['tool_call_id'] for message in second_request[3:]], ['mul', 'div', 'step'])
        self.assertEqual(second_request[-1]['content'], '0')
        self.assertNotIn('provider history fixture', json.dumps(context.to_dict()))

    def test_limit_stops_before_tools_when_no_follow_up_request_is_available(self):
        client = Mock()
        client.complete.return_value = ({'tool_calls': [tool_call('next', 'touch')]}, {})
        execute = Mock()
        toolbox = {'touch': Tool('touch', 'Sample effect.', object_schema({}), execute)}

        with self.assertRaisesRegex(RuntimeError, '1 步上限'):
            Agent(client, toolbox, max_steps=1).run('调用工具')

        client.complete.assert_called_once()
        execute.assert_not_called()

    @patch('agent_port.__main__.load_env')
    @patch('agent_port.__main__.ChatClient')
    def test_cli_prints_trace_and_discovers_mcp_tools(self, make_client, _load_env):
        client = make_client.return_value
        call = tool_call('calc', 'calculator', operator='add', first_number=41, second_number=1)
        client.complete.side_effect = [({'tool_calls': [call]}, {}), ({'content': '结果是 42。'}, {})]
        stdout, stderr = io.StringIO(), io.StringIO()

        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(['ep07', 'agent', '用计算器算 41 加 1', '--trace', '--max-steps', '2'])

        self.assertEqual(status, 0)
        answer, trace = stdout.getvalue().split('\n', 1)
        self.assertEqual(answer, '结果是 42。')
        self.assertEqual(json.loads(trace)['current_step'], 1)
        self.assertIn('[工具结果] 42', stderr.getvalue())
        definitions = client.complete.call_args_list[0].kwargs['tools']
        self.assertIn('get_summary', {entry['function']['name'] for entry in definitions})

    def test_react_keeps_expense_write_recovery_with_mcp(self):
        with ExpenseServer(port=0, api_key='ep07-test-key') as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            sample = server.store.create({'description': '演示咖 啡', 'amount': 18, 'category': 'Food',
                                          'date': '2026-07-21'})
            client = Mock()
            client.complete.side_effect = [
                ({'tool_calls': [tool_call('bad', 'update_expense', id='演示咖啡', amount=50)]}, {}),
                ({'tool_calls': [tool_call('lookup', 'list_expenses', description='演示咖啡', date='2026-07-21')]}, {}),
                ({'content': '提前声称成功。'}, {}),
                ({'tool_calls': [tool_call('update', 'update_expense', id=sample['id'], amount=50)]}, {}),
                ({'content': '已改为 50。'}, {}),
            ]
            try:
                with patch.dict(os.environ, {'EXPENSE_API_URL': f'http://127.0.0.1:{server.server_port}',
                                             'EXPENSE_API_KEY': 'ep07-test-key'}):
                    result = run_agent(client, '把 2026-07-21 的演示咖啡改成 50')
                self.assertEqual(result.output, '已改为 50。')
                self.assertEqual(result.context.current_step, 3)
                self.assertIn('使用工具返回的 UUID 重试', client.complete.call_args_list[3].args[0][0]['content'])
                self.assertEqual(server.store.get(sample['id'])['amount'], 50)
            finally:
                server.shutdown()
                worker.join()


if __name__ == '__main__':
    unittest.main()
