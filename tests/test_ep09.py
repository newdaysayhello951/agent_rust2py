import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

from agent_port.__main__ import main
from agent_port.ep07 import ExecutionContext
from agent_port.ep09 import ContextOptimizer
from agent_port.http import ApiError


def tool_call(call_id, name='read_file'):
    arguments = json.dumps({'file_path': f'{call_id}.txt'})
    return {'id': call_id, 'type': 'function', 'function': {'name': name, 'arguments': arguments}}


def tool_round(call_id, content, name='read_file'):
    call = tool_call(call_id, name)
    return [{'role': 'assistant', 'tool_calls': [call], 'reasoning_content': 'Previous tool reasoning.'},
            {'role': 'tool', 'tool_call_id': call_id, 'content': json.dumps(content)}]


class Ep09Tests(unittest.TestCase):
    def setUp(self):
        self.prefix = [{'role': 'system', 'content': 'Instructions'}, {'role': 'user', 'content': 'Read files'}]

    def test_sliding_keeps_the_whole_parallel_tool_round(self):
        client = Mock()
        old = tool_round('old', 'x' * 2100)
        recent = tool_round('new', 'First result')
        recent[0]['tool_calls'].append(tool_call('parallel'))
        recent.append({'role': 'tool', 'tool_call_id': 'parallel', 'content': 'Second result'})
        messages = self.prefix + old + recent

        ContextOptimizer(client, strategy='sliding', token_threshold=10, keep_recent=1)(ExecutionContext(), messages)

        self.assertEqual(messages, self.prefix + recent)
        client.complete.assert_not_called()

    def test_sliding_retains_write_calls_and_receipts(self):
        old = tool_round('old', 'Old lookup')
        write = tool_round('write', 'Write succeeded', name='update_expense')
        recent = tool_round('new', 'New lookup')
        messages = self.prefix + old + write + recent

        ContextOptimizer(Mock(), strategy='sliding', token_threshold=10, keep_recent=1)(ExecutionContext(), messages)

        self.assertEqual(messages, self.prefix + write + recent)

    @patch('agent_port.__main__.load_env')
    @patch('agent_port.__main__.ChatClient')
    def test_files_cli_compacts_request_but_keeps_a_full_trace(self, chat_client, _load_env):
        client = chat_client.return_value
        client.complete.side_effect = [({'tool_calls': [tool_call('old')]}, {'total_tokens': 20}),
                                       ({'tool_calls': [tool_call('new')]}, {'total_tokens': 30}),
                                       ({'content': 'Files read.'}, {'total_tokens': 40})]
        output, trace = io.StringIO(), io.StringIO()
        contents = ['old content ' * 180, 'recent content']
        with patch('agent_port.file_explorer.Path.read_text', side_effect=contents), \
                redirect_stdout(output), redirect_stderr(trace):
            status = main(['ep09', 'files', 'Read both files', '--root', str(Path(__file__).parent), '--trace',
                               '--context-strategy', 'compact', '--context-threshold', '100', '--keep-recent', '2'])

        self.assertEqual(status, 0)
        requests = client.complete.call_args_list[-1].args[0]
        tool_results = {item['tool_call_id']: item['content'] for item in requests if item['role'] == 'tool'}
        self.assertIn('已读取「old.txt」', tool_results['old'])
        self.assertIn('recent content', tool_results['new'])
        self.assertIn('旧工具结果压缩', trace.getvalue())
        result = json.loads(output.getvalue().split('\n', 1)[1])
        self.assertEqual(result['usage']['total_tokens'], 90)
        self.assertIn('old content ' * 180, result['events'][2]['content'][0]['content'])

    def test_summary_is_reused_and_includes_only_new_history(self):
        client = Mock()
        client.complete.side_effect = [({'content': 'Initial summary.'}, {'total_tokens': 60}),
                                       ({'content': 'Updated summary.'}, {'total_tokens': 70})]
        first = tool_round('first', 'First finding ' + 'x' * 2100)
        middle = tool_round('middle', 'Middle finding')
        recent = tool_round('recent', 'Recent finding')
        last = tool_round('last', 'Last finding')
        context = ExecutionContext()
        optimizer = ContextOptimizer(client, strategy='summarize', token_threshold=450, keep_recent=2)

        messages = deepcopy(self.prefix + first + middle)
        optimizer(context, messages)
        self.assertIn('Initial summary.', messages[0]['content'])
        self.assertEqual(messages[1:], [self.prefix[1], *middle])

        messages = deepcopy(self.prefix + first + middle + recent)
        optimizer(context, messages)
        self.assertIn('Initial summary.', messages[0]['content'])
        self.assertEqual(client.complete.call_count, 1)

        large_middle = tool_round('large', 'Large finding ' + 'z' * 2100)
        messages = deepcopy(self.prefix + first + middle + recent + large_middle + last)
        optimizer(context, messages)
        self.assertIn('Updated summary.', messages[0]['content'])
        self.assertEqual(messages[1:], [self.prefix[1], *last])
        summary_prompt = client.complete.call_args.args[0][1]['content']
        self.assertIn('Initial summary.', summary_prompt)
        self.assertIn('Large finding', summary_prompt)
        self.assertIn('tool large 预览（前 200/', summary_prompt)
        self.assertNotIn('First finding', summary_prompt)
        self.assertEqual(context.usage['total_tokens'], 130)

    def test_summary_failure_keeps_the_current_request(self):
        client = Mock()
        client.complete.side_effect = ApiError('summary unavailable')
        original = self.prefix + tool_round('old', 'x' * 2100) + tool_round('new', 'Recent result')
        messages = deepcopy(original)
        context = ExecutionContext()

        ContextOptimizer(client, strategy='summarize', token_threshold=10, keep_recent=2)(context, messages)

        client.complete.assert_called_once()
        self.assertEqual(messages, original)
        self.assertEqual(context.state, {})

    def test_auto_summarizes_only_when_compaction_is_insufficient(self):
        old = tool_round('old', 'Read detail. ' * 180)
        recent = tool_round('recent', 'Recent result')
        client = Mock()
        client.complete.return_value = ({'content': 'Earlier files inspected.'}, {})
        optimizer = ContextOptimizer(client, token_threshold=500, keep_recent=2)
        messages = self.prefix + old + recent

        optimizer(ExecutionContext(), messages)

        self.assertIn('已读取「old.txt」', messages[3]['content'])
        client.complete.assert_not_called()

        large_listing = tool_round('listing', 'A long directory listing. ' * 180, name='list_files')
        messages = self.prefix + old + large_listing + recent

        optimizer(ExecutionContext(), messages)

        self.assertIn('Earlier files inspected.', messages[0]['content'])
        self.assertEqual(messages[1:], [self.prefix[1], *recent])
        client.complete.assert_called_once()
