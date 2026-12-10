import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

from agent_port.__main__ import main
from agent_port.ep05 import run_agent
from agent_port.llm import ChatClient
from agent_port.tools import calculate, web_search


def tool_call(call_id, name, arguments):
    return {'id': call_id, 'type': 'function',
            'function': {'name': name, 'arguments': json.dumps(arguments)}}


def response(content, calls=None):
    message = {'role': 'assistant', 'content': content}
    if calls is not None:
        message['tool_calls'] = calls
    return {'choices': [{'message': message}]}


class Ep05Tests(unittest.TestCase):
    def test_calculator(self):
        self.assertEqual(calculate('add', 1, 2), 3)
        self.assertEqual(calculate('subtract', 1, 2), -1)
        self.assertEqual(calculate('divide', 7, 2), 3.5)
        self.assertEqual(calculate('multiply', 123456789, 987654321), 121932631112635269)
        with self.assertRaisesRegex(ValueError, '除数不能为零'):
            calculate('divide', 7, 0)

    @patch.dict('os.environ', {'TAVILY_API_KEY': 'test-tavily-key'})
    @patch('agent_port.tools.request_json')
    def test_web_search(self, request):
        hit = {'title': 'Example', 'url': 'https://example.com', 'content': 'A result'}
        request.return_value = {'results': [hit | {'score': 0.9}], 'answer': 'Summary'}
        self.assertEqual(web_search('example', topic='news', time_range='day'), {'results': [hit], 'answer': 'Summary'})
        args, sent = request.call_args
        self.assertEqual(args[0], 'https://api.tavily.com/search')
        self.assertEqual(sent['headers'], {'Authorization': 'Bearer test-tavily-key'})
        self.assertEqual(sent['body'], {'query': 'example', 'max_results': 2, 'topic': 'news',
                                        'time_range': 'day', 'search_depth': 'advanced', 'include_answer': True})

    @patch('agent_port.__main__.load_env')
    @patch('agent_port.__main__.ChatClient')
    @patch('agent_port.llm.request_json')
    def test_cli_sends_tool_result_to_model(self, request, make_client, _load_env):
        make_client.return_value = ChatClient(api_key='test-zhipu-key', base_url='https://open.bigmodel.cn/api/paas/v4')
        calls = [tool_call('calc-1', 'calculator', {'operator': 'multiply', 'first_number': 8, 'second_number': 7}),
                 tool_call('calc-2', 'calculator', {'operator': 'divide', 'first_number': 1, 'second_number': 0})]
        tool_response = response(None, calls)
        tool_response['choices'][0]['message']['reasoning_content'] = 'provider reasoning fixture'
        request.side_effect = [tool_response, response('8 乘以 7 等于 56。')]
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            exit_code = main(['ep05', 'agent', '用计算器算 8 乘以 7', '--trace'])

        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout.getvalue().strip(), '8 乘以 7 等于 56。')
        self.assertIn('[工具结果] 56', stderr.getvalue())
        first, second = [call.kwargs['body'] for call in request.call_args_list]
        self.assertEqual([entry['function']['name'] for entry in first['tools']], ['calculator', 'web_search'])
        self.assertEqual(second['tools'], first['tools'])
        self.assertEqual(len(first['messages']), 2)
        assistant, result, error = second['messages'][-3:]
        self.assertEqual(assistant['tool_calls'], calls)
        self.assertEqual(assistant['reasoning_content'], 'provider reasoning fixture')
        self.assertEqual(result, {'role': 'tool', 'tool_call_id': 'calc-1', 'content': '56'})
        self.assertEqual(error['tool_call_id'], 'calc-2')
        self.assertIn('除数不能为零', json.loads(error['content'])['error'])

    @patch.dict('os.environ', {'TAVILY_API_KEY': 'test-tavily-key'})
    @patch('agent_port.tools.request_json')
    def test_agent_returns_search_sources_to_model(self, request):
        client = Mock()
        call = tool_call('search-1', 'web_search', {'query': 'example'})
        client.complete.side_effect = [({'tool_calls': [call]}, {}), ({'content': '见来源。'}, {})]
        hit = {'title': 'Example', 'url': 'https://example.com', 'content': 'A result'}
        request.return_value = {'results': [hit]}

        self.assertEqual(run_agent(client, '请搜索 example'), '见来源。')
        tool_message = client.complete.call_args.args[0][-1]
        self.assertEqual(tool_message['tool_call_id'], 'search-1')
        self.assertEqual(json.loads(tool_message['content']), {'results': [hit]})

    def test_round_limit_stops_repeated_requests(self):
        client = Mock()
        call = tool_call('bogus', 'unknown', {})
        client.complete.return_value = ({'tool_calls': [call]}, {})
        with self.assertRaisesRegex(RuntimeError, '1 轮工具调用上限'):
            run_agent(client, 'Repeated call', max_tool_rounds=1)
        self.assertEqual(client.complete.call_count, 2)
        second_request = client.complete.call_args.args[0]
        self.assertEqual(second_request[-1]['tool_call_id'], 'bogus')
        self.assertIn('未注册工具', json.loads(second_request[-1]['content'])['error'])


if __name__ == '__main__':
    unittest.main()
