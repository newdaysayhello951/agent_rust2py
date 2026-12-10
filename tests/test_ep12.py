import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agent_port.__main__ import main
from agent_port.ep07 import ExecutionContext
from agent_port.ep12 import build_process_tools, create_tasks


def proposed_call(call_id, name, **arguments):
    return {'tool_calls': [{'id': call_id, 'type': 'function',
                            'function': {'name': name, 'arguments': json.dumps(arguments)}}]}, {}


class Ep12Tests(unittest.TestCase):
    def test_plan_formats_the_three_statuses_and_rejects_unknown_ones(self):
        self.assertEqual(create_tasks([{'content': 'A', 'status': 'completed'},
                                       {'content': 'B', 'status': 'in_progress'},
                                       {'content': 'C', 'status': 'pending'}]), '[x] ~~A~~\n[>] **B**\n[ ] C')
        with self.assertRaisesRegex(ValueError, '状态'):
            create_tasks([{'content': 'A', 'status': 'done'}])
        tool = build_process_tools()['reflection']
        self.assertEqual(tool.parameters['required'], ['analysis'])
        context = ExecutionContext()
        self.assertEqual(tool.execute(context, analysis='Checked the source.'), 'Reflection recorded: Checked the source.')
        with self.assertRaisesRegex(ValueError, '布尔值'):
            tool.execute(context, analysis='Try another source.', need_replan='true')

    @patch('agent_port.__main__.load_env')
    @patch('agent_port.__main__.ChatClient')
    @patch('agent_port.ep08.search_web')
    def test_research_traces_failure_reflection_fallback_and_final_answer(self, search, chat, _load_env):
        search.return_value = {'results': [{'title': 'Campus', 'url': 'https://example.test/campus', 'content': '2016'}]}
        client = chat.return_value
        client.complete.side_effect = [
            proposed_call('wiki', 'get_wikipedia_page', title='Campus'),
            proposed_call('plan', 'create_tasks', tasks=[{'content': 'Find an official source', 'status': 'in_progress'},
                                                        {'content': 'Check the year', 'status': 'pending'}]),
            proposed_call('replan', 'reflection', analysis='Wikipedia unavailable. Try web search.', need_replan=True),
            proposed_call('new-plan', 'create_tasks', tasks=[{'content': 'Use web search', 'status': 'in_progress'}]),
            proposed_call('search', 'web_search', query='Campus official site'),
            proposed_call('update', 'create_tasks', tasks=[{'content': 'Find an official source', 'status': 'completed'},
                                                          {'content': 'Check the year', 'status': 'completed'}]),
            proposed_call('check', 'reflection', analysis='The source names 2016.'),
            proposed_call('finish', 'final_answer', text='2016: https://example.test/campus'),
        ]
        output, trace = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(trace):
            status = main(['ep12', 'research', 'Find the founding year.', '--trace'])
        self.assertEqual(status, 0)
        search.assert_called_once_with(query='Campus official site')
        reply, record = output.getvalue().split('\n', 1)
        self.assertEqual(reply, '2016: https://example.test/campus')
        results = [item for event in json.loads(record)['events'] for item in event['content']
                   if item['type'] == 'tool_result']
        self.assertEqual([item['name'] for item in results],
                         ['get_wikipedia_page', 'create_tasks', 'reflection', 'create_tasks', 'web_search', 'create_tasks',
                          'reflection', 'final_answer'])
        self.assertEqual(results[0]['status'], 'error')
        self.assertIn('REPLAN NEEDED', results[2]['content'])
        self.assertIn('[x]', results[5]['content'])
        self.assertEqual(results[-1]['status'], 'success')

    @patch('agent_port.__main__.load_env')
    @patch('agent_port.__main__.ChatClient')
    @patch('agent_port.ep08.search_web')
    def test_replanning_blocks_search_and_final_until_a_valid_plan(self, search, chat, _load_env):
        search.return_value = {'results': []}
        requests = [proposed_call('reflect', 'reflection', analysis='Try another source.', need_replan=True),
                    proposed_call('skip-search', 'web_search', query='Must not be sent'),
                    proposed_call('skip-final', 'final_answer', text='Must not end the run')]
        batch = ({'tool_calls': [request[0]['tool_calls'][0] for request in requests]}, {})
        client = chat.return_value
        client.complete.side_effect = [batch, proposed_call('empty', 'create_tasks', tasks=[]),
                                       proposed_call('early-final', 'final_answer', text='Still blocked'),
                                       proposed_call('new-plan', 'create_tasks', tasks=[
                                           {'content': 'Search again', 'status': 'in_progress'}]),
                                       proposed_call('allowed-search', 'web_search', query='Allowed'),
                                       proposed_call('final', 'final_answer', text='No reliable sources.')]
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(io.StringIO()):
            status = main(['ep12', 'research', 'Find sources.', '--trace'])

        self.assertEqual(status, 0)
        search.assert_called_once_with(query='Allowed')
        reply, record = output.getvalue().split('\n', 1)
        self.assertEqual(reply, 'No reliable sources.')
        results = [item for event in json.loads(record)['events'] for item in event['content']
                   if item['type'] == 'tool_result']
        self.assertEqual([item['status'] for item in results],
                         ['success', 'error', 'error', 'error', 'error', 'success', 'success', 'success'])
        for request in client.complete.call_args_list[1:4]:
            self.assertEqual([tool['function']['name'] for tool in request.kwargs['tools']], ['create_tasks'])

    @patch('agent_port.__main__.load_env')
    @patch('agent_port.__main__.ChatClient')
    @patch('agent_port.ep10.connect_expenses')
    def test_ep12_standard_agent_exposes_planning_reflection_and_memory(self, connect, chat, _load_env):
        connect.return_value.__enter__.return_value.toolbox.return_value = {}
        client = chat.return_value
        client.complete.side_effect = [
            proposed_call('reflect', 'reflection', analysis='Need a plan before answering.', need_replan=True),
            ({'content': 'Premature answer.'}, {}),
            proposed_call('plan', 'create_tasks', tasks=[{'content': 'Review context.', 'status': 'in_progress'}]),
            ({'content': 'Ready.'}, {}),
        ]
        root = Path(__file__).parent
        output = io.StringIO()
        with redirect_stdout(output):
            status = main(['ep12', 'agent', 'Hello!', '--root', str(root),
                           '--memory-db', str(root / 'unused-ep12-memory.db')])
        self.assertEqual(status, 0)
        self.assertIn('Ready.', output.getvalue())
        self.assertNotIn('Premature answer.', output.getvalue())
        tools = {tool['function']['name'] for tool in client.complete.call_args.kwargs['tools']}
        self.assertTrue({'create_tasks', 'reflection', 'recall_memory', 'read_file', 'web_search'} <= tools)
        self.assertNotIn('get_wikipedia_page', tools)
