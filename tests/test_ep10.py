import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from agent_port.__main__ import main
from agent_port.ep07 import Agent, ExecutionContext
from agent_port.ep09 import ContextOptimizer
from agent_port.ep10 import SessionAgent
from agent_port.tools import Tool


def tool_call(call_id, name, **arguments):
    return {'id': call_id, 'type': 'function',
            'function': {'name': name, 'arguments': json.dumps(arguments)}}


class Ep10Tests(unittest.TestCase):
    @patch('agent_port.__main__.load_env')
    @patch('agent_port.__main__.ChatClient')
    @patch('agent_port.ep10.connect_expenses')
    def test_terminal_walkthrough(self, connect, chat, _load_env):
        connect.return_value.__enter__.return_value.toolbox.return_value = {}
        root = Path(__file__).parent / f'.ep10-demo-{uuid4().hex}'
        root.mkdir()
        self.addCleanup(root.rmdir)
        draft = root / 'draft.txt'
        self.addCleanup(draft.unlink, missing_ok=True)
        draft.write_text('EP10 test fixture', encoding='utf-8')

        remember = '记住：会议是周五下午 3 点。'
        followup = '刚才说的是几点？'
        delete = '删除 draft.txt。'
        answers = [
            {'content': '记住了。'},
            {'content': '周五下午 3 点。'},
            {'content': '不知道。'},
            {'tool_calls': [tool_call('declined', 'delete_file', file_path='draft.txt')]},
            {'content': '文件已保留。'},
            {'tool_calls': [tool_call('approved', 'delete_file', file_path='draft.txt')]},
            {'content': '文件已删除。'},
        ]
        client = chat.return_value
        client.complete.side_effect = [(answer, {}) for answer in answers]
        inputs = iter([remember, followup, '/new', followup, delete, 'n', delete, 'y', '/quit'])
        confirmation_inputs = []

        def terminal_input(prompt):
            answer = next(inputs)
            if prompt.startswith('确认执行'):
                # The same file must still be present at both confirmation prompts.
                self.assertTrue(draft.is_file())
                confirmation_inputs.append(answer)
            return answer

        output = io.StringIO()
        with patch('builtins.input', side_effect=terminal_input), redirect_stdout(output):
            status = main(['ep10', '--root', str(root)])

        self.assertEqual(status, 0)
        requests = [call.args[0] for call in client.complete.call_args_list]
        self.assertEqual([msg['content'] for msg in requests[1][1:]], [remember, '记住了。', followup])
        self.assertEqual([msg['content'] for msg in requests[2][1:]], [followup])
        self.assertEqual(confirmation_inputs, ['n', 'y'])
        self.assertFalse(draft.exists())
        self.assertIn('用户未确认', json.loads(requests[4][-1]['content'])['error'])
        self.assertEqual(json.loads(requests[6][-1]['content']), '已删除文件 draft.txt。')

    @patch('agent_port.__main__.load_env')
    @patch('agent_port.__main__.ChatClient')
    @patch('agent_port.ep10.connect_expenses')
    def test_cli_reuses_history_until_new_session(self, connect, chat, _load_env):
        connect.return_value.__enter__.return_value.toolbox.return_value = {
            'list_expenses': Tool('list_expenses', '', {}, Mock())}
        client = chat.return_value
        client.complete.side_effect = [({'content': 'Got it.'}, {'total_tokens': 20}),
                                       ({'content': 'Friday.'}, {'total_tokens': 30}),
                                       ({'content': 'Fresh conversation.'}, {'total_tokens': 10})]
        inputs = ['/help', 'The event is Friday.', '/session', 'When is it?', '/new', 'New question.', '/quit']
        output = io.StringIO()

        with patch('builtins.input', side_effect=inputs), redirect_stdout(output):
            status = main(['ep10', '--root', str(Path(__file__).parent)])

        self.assertEqual(status, 0)
        calls = client.complete.call_args_list
        self.assertEqual(len(calls), 3)
        self.assertEqual([msg['content'] for msg in calls[1].args[0][1:]],
                         ['The event is Friday.', 'Got it.', 'When is it?'])
        self.assertEqual([msg['content'] for msg in calls[2].args[0][1:]], ['New question.'])
        names = {tool['function']['name'] for tool in calls[0].kwargs['tools']}
        self.assertTrue({'calculator', 'web_search', 'list_expenses', 'read_file'} <= names)
        self.assertIn('合计 50 tokens', output.getvalue())
        self.assertIn('合计 10 tokens', output.getvalue())
        self.assertIn('当前会话：', output.getvalue())

    def test_confirmation_pauses_and_resumes_only_the_matching_tool(self):
        delete = Mock(return_value='Removed')
        read = Mock(return_value='Read succeeded')
        client = Mock()
        calls = [tool_call('delete', 'delete_file', file_path='draft.txt'),
                 tool_call('read', 'read_file', file_path='notes.txt')]
        client.complete.side_effect = [({'tool_calls': calls}, {}), ({'content': 'Finished.'}, {})]
        agent = Agent(client, {'delete_file': Tool('delete_file', '', {}, delete, requires_confirmation=True),
                               'read_file': Tool('read_file', '', {}, read)})
        turn = agent.run_steps('Read the notes and remove the draft.')

        pending, = next(turn)

        self.assertEqual(pending.tool_call_id, 'delete')
        self.assertEqual(pending.arguments, {'file_path': 'draft.txt'})
        read.assert_called_once_with(file_path='notes.txt')
        delete.assert_not_called()
        self.assertEqual(client.complete.call_count, 1)
        with self.assertRaises(StopIteration) as stopped:
            turn.send({'delete': True})
        self.assertEqual(stopped.exception.value.output, 'Finished.')
        delete.assert_called_once_with(file_path='draft.txt')
        messages = client.complete.call_args.args[0]
        self.assertEqual([msg['tool_call_id'] for msg in messages if msg['role'] == 'tool'], ['delete', 'read'])

    def test_denied_expense_delete_leaves_the_next_question_usable(self):
        delete = Mock()
        client = Mock()
        call = tool_call('first', 'delete_expense', id='sample')
        client.complete.side_effect = [({'tool_calls': [call]}, {}), ({'content': 'Deleted.'}, {}),
                                       ({'content': 'The expense is still there.'}, {})]
        agent = Agent(client, {'delete_expense': Tool('delete_expense', '', {}, delete, requires_confirmation=True)})
        sessions = SessionAgent(agent)
        session = sessions.new_session()

        denied = sessions.run(session.session_id, 'Delete.', confirm=lambda _: {'first': False})
        next_answer = sessions.run(session.session_id, 'Is it still there?')

        self.assertIn('用户未确认', denied.output)
        self.assertEqual(next_answer.output, 'The expense is still there.')
        self.assertEqual(len(denied.context.events), 4)
        delete.assert_not_called()

    def test_closing_paused_turn_records_a_result_without_deleting(self):
        delete = Mock()
        client = Mock()
        client.complete.return_value = ({'tool_calls': [tool_call('draft', 'delete_file', file_path='draft.txt')]}, {})
        agent = Agent(client, {'delete_file': Tool('delete_file', '', {}, delete, requires_confirmation=True)})
        context = ExecutionContext()
        turn = agent.run_steps('Delete the draft.', context=context)

        next(turn)
        turn.close()

        delete.assert_not_called()
        self.assertEqual(context.events[-1].content[0]['status'], 'error')
        self.assertEqual(context.events[-1].content[0]['tool_call_id'], 'draft')

    def test_context_optimizer_keeps_the_active_user_question(self):
        request = tool_call('lookup', 'read_file', file_path='notes.txt')
        old_call = tool_call('previous', 'read_file', file_path='index.txt')
        active_question = {'role': 'user', 'content': 'Find the deadline in the notes.'}
        messages = [{'role': 'user', 'content': 'First question'},
                    {'role': 'assistant', 'content': 'Old answer ' * 100}, active_question,
                    {'role': 'assistant', 'tool_calls': [old_call]},
                    {'role': 'tool', 'tool_call_id': 'previous', 'content': 'Long index ' * 100},
                    {'role': 'assistant', 'tool_calls': [request]},
                    {'role': 'tool', 'tool_call_id': 'lookup', 'content': 'Friday'}]

        ContextOptimizer(Mock(), strategy='sliding', token_threshold=10, keep_recent=1)(ExecutionContext(), messages)

        self.assertEqual(messages[1], active_question)
        self.assertEqual(messages[-1]['content'], 'Friday')
        self.assertEqual(len(messages), 4)

    def test_context_summary_reuses_history_without_dropping_the_active_question(self):
        client = Mock()
        client.complete.return_value = ({'content': 'Found the meeting notice.'}, {})
        context = ExecutionContext()
        active_question = {'role': 'user', 'content': 'Which room is it in?'}
        initial = [{'role': 'system', 'content': 'Answer accurately.'},
                   {'role': 'user', 'content': 'Find the meeting notice.'},
                   {'role': 'assistant', 'content': 'Notice archive ' * 200}, active_question,
                   {'role': 'assistant', 'tool_calls': [tool_call('notice', 'read_file', file_path='new.txt')]},
                   {'role': 'tool', 'tool_call_id': 'notice', 'content': 'Room 302.'}]
        optimizer = ContextOptimizer(client, strategy='summarize', token_threshold=450, keep_recent=2)

        first = initial.copy()
        optimizer(context, first)
        second = initial.copy()
        optimizer(context, second)

        self.assertIn('Found the meeting notice.', first[0]['content'])
        self.assertEqual(first[2], active_question)
        self.assertEqual(second, first)
        client.complete.assert_called_once()

    @patch('agent_port.__main__.load_env')
    @patch('agent_port.__main__.ChatClient')
    @patch('agent_port.ep10.connect_expenses')
    def test_terminal_mcp_delete_is_only_forwarded_after_approval(self, connect, chat, _load_env):
        delete = Mock(return_value='Deleted a test expense')
        connect.return_value.__enter__.return_value.toolbox.return_value = {
            'delete_expense': Tool('delete_expense', '', {}, delete)}
        request = tool_call('delete', 'delete_expense', id='test-entry')
        chat.return_value.complete.side_effect = [({'tool_calls': [request]}, {}), ({'content': 'Done.'}, {})]

        def approve(_prompt):
            delete.assert_not_called()
            return 'y'

        with patch('builtins.input', side_effect=approve), redirect_stdout(io.StringIO()):
            status = main(['ep10', 'agent', 'Delete test-entry', '--root', str(Path(__file__).parent)])

        self.assertEqual(status, 0)
        delete.assert_called_once_with(id='test-entry')
