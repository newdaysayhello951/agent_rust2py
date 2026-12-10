import io
import json
import os
import unittest
from contextlib import redirect_stdout
from threading import Thread
from unittest.mock import Mock, patch

from agent_port.__main__ import main
from agent_port.ep06 import connect_expenses, run_agent
from agent_port.expense_api import ExpenseServer
from agent_port.http import ApiError, open_http, request_json


def tool_message(call_id, tool, **arguments):
    return {'tool_calls': [{'id': call_id, 'type': 'function',
                            'function': {'name': tool, 'arguments': json.dumps(arguments, ensure_ascii=False)}}]}, {}


class Ep06Tests(unittest.TestCase):
    def setUp(self):
        self.server = ExpenseServer(port=0, api_key='test-expense-key')
        worker = Thread(target=self.server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(self.server.shutdown)
        self.base_url = f'http://127.0.0.1:{self.server.server_port}'
        environment = patch.dict(os.environ, {'EXPENSE_API_URL': self.base_url, 'EXPENSE_API_KEY': 'test-expense-key'})
        environment.start()
        self.addCleanup(environment.stop)

    def test_mcp_tools_and_expense_crud(self):
        with open_http(self.base_url + '/health') as response:
            self.assertEqual(response.read(), b'ok')
        with self.assertRaises(ApiError) as error:
            request_json(self.base_url + '/expenses')
        self.assertEqual(error.exception.status, 401)

        with connect_expenses() as mcp:
            child = mcp.process
            names = {entry['name'] for entry in mcp.list_tools()}
            self.assertEqual(names, {'list_expenses', 'get_expense', 'create_expense',
                                     'update_expense', 'delete_expense', 'get_summary'})
            july_food = mcp.call_tool('list_expenses', category='food', month='2026-07')
            self.assertEqual([item['amount'] for item in july_food], [42.50, 120.00])

            created = mcp.call_tool('create_expense', description='测试咖啡', amount=28, category='Food', date='2026-07-21')
            expense_id = created['id']
            updated = mcp.call_tool('update_expense', id=expense_id, amount=30)
            self.assertEqual(updated, {**created, 'amount': 30})

            with self.assertRaisesRegex(ApiError, 'HTTP 400'):
                mcp.call_tool('update_expense', id=expense_id, amount=-1, description='should never be saved')
            self.assertEqual(mcp.call_tool('get_expense', id=expense_id), updated)
            summary = mcp.call_tool('get_summary', month='2026-07')
            self.assertAlmostEqual(summary['total'], 296.49)
            self.assertEqual(summary['by_category'][0], {'category': 'Food', 'total': 192.5, 'count': 3})

            self.assertIsNone(mcp.call_tool('delete_expense', id=expense_id))
            with self.assertRaisesRegex(ApiError, 'HTTP 404'):
                mcp.call_tool('get_expense', id=expense_id)
        self.assertEqual(child.poll(), 0)

    def test_agent_sends_expense_result_back_to_model(self):
        client = Mock()
        model_request = {'id': 'summary-1', 'type': 'function',
                         'function': {'name': 'get_summary', 'arguments': '{"month":"2026-07"}'}}
        client.complete.side_effect = [({'tool_calls': [model_request]}, {}), ({'content': '2026 年 7 月支出 266.49。'}, {})]

        self.assertEqual(run_agent(client, '查询 2026 年 7 月支出'), '2026 年 7 月支出 266.49。')
        first_request, second_request = client.complete.call_args_list
        names = {entry['function']['name'] for entry in first_request.kwargs['tools']}
        self.assertEqual(len(names), 8)
        self.assertTrue({'calculator', 'web_search', 'get_summary'} <= names)
        tool_message = second_request.args[0][-1]
        self.assertEqual(tool_message['tool_call_id'], 'summary-1')
        self.assertAlmostEqual(json.loads(tool_message['content'])['total'], 266.49)

    def test_mcp_supports_date_and_description_lookups(self):
        coffee = self.server.store.create({'description': 'ep06测试咖 啡', 'amount': 18,
                                           'category': 'Food', 'date': '2026-07-21'})
        other_date = self.server.store.create({**coffee, 'date': '2026-07-22'})
        with connect_expenses() as mcp:
            self.assertEqual(mcp.call_tool('list_expenses', date='2026-07-21'), [coffee])
            self.assertEqual(mcp.call_tool('list_expenses', description='ep06测试咖啡'), [coffee, other_date])
            self.assertEqual(mcp.call_tool('list_expenses', date='2026-07-21', description='ep06测试咖啡'), [coffee])
            self.assertEqual(mcp.call_tool('list_expenses', month='2026-06', date='2026-07-21'), [])

    def test_agent_recovers_from_using_expense_description_as_id(self):
        coffee = self.server.store.create({'description': 'ep06测试咖 啡', 'amount': 18,
                                           'category': 'Food', 'date': '2026-07-21'})
        content = {'content': '已改成 30，Food 合计 192.50。'}, {}
        client = Mock()
        client.complete.side_effect = [
            tool_message('bad-id', 'update_expense', id='ep06测试咖啡', amount=30),
            tool_message('find', 'list_expenses', date='2026-07-21', description='ep06测试咖啡'),
            content,
            tool_message('correct-id', 'update_expense', id=coffee['id'], amount=30),
            tool_message('summary', 'get_summary', month='2026-07'),
            content,
        ]

        result = run_agent(client, '找到 2026-07-21 的 ep06测试咖啡，把金额改为 30，再查 Food 合计。')

        self.assertEqual(result, '已改成 30，Food 合计 192.50。')
        self.assertEqual(self.server.store.get(coffee['id'])['amount'], 30)
        self.assertEqual(self.server.store.summary('2026-07')['by_category'][0]['total'], 192.5)
        correction = client.complete.call_args_list[3].args[0]
        self.assertIn('使用工具返回的 UUID 重试', correction[0]['content'])
        self.assertIn(coffee['id'], correction[-1]['content'])

    def test_agent_does_not_report_success_when_the_update_failed(self):
        coffee = self.server.store.create({'description': 'ep06测试咖 啡', 'amount': 18,
                                           'category': 'Food', 'date': '2026-07-21'})
        false_success = {'content': '已经修改为 30，Food 合计 192.50。'}, {}
        client = Mock()
        client.complete.side_effect = [
            tool_message('bad-id', 'update_expense', id='ep06测试咖啡', amount=30),
            tool_message('find', 'list_expenses', category='Food', month='2026-07'),
            false_success,
            false_success,
        ]

        result = run_agent(client, '把 ep06测试咖啡改成 30。')

        self.assertIn('修改账目失败', result)
        self.assertIn('账目 ID 必须是 UUID', result)
        self.assertNotIn('已经修改', result)
        self.assertEqual(self.server.store.get(coffee['id'])['amount'], 18)
        self.assertEqual(self.server.store.summary('2026-07')['by_category'][0]['total'], 180.5)

    @patch('agent_port.__main__.load_env')
    @patch('agent_port.__main__.ChatClient', side_effect=AssertionError('MCP should not call the model'))
    def test_cli_can_call_mcp_without_a_model(self, _client, _load_env):
        output = io.StringIO()
        with redirect_stdout(output):
            status = main(['ep06', 'mcp', '--tool', 'get_summary', '--tool-args', '{"month":"2026-06"}'])
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(output.getvalue())['total'], 385.0)


if __name__ == '__main__':
    unittest.main()
