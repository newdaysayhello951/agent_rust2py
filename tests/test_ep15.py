import io
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import Mock, patch

from agent_port import ep15
from agent_port.__main__ import parse_args
from agent_port.ep07 import PendingToolCall
from agent_port.http import ApiError
from agent_port.multi_agent import AgentNode, RunOptions
from agent_port.tools import Tool
from test_ep14 import ScriptedClient, call


class Episode15Tests(unittest.TestCase):
    def test_cli_interactive_and_one_shot(self):
        self.assertEqual(parse_args(['ep15']).action, 'chat')
        args = parse_args(['ep15', 'agent', '测试', '--remember', '--memory-db', 'a.db'])
        self.assertEqual((args.prompt, args.remember, args.memory_db), ('测试', True, 'a.db'))

    def test_approval_batch_completes_before_the_handoff(self):
        received = []
        client = ScriptedClient(
            (call('transfer_to_agent', 'hop', agent_name='expert'),
             call('protected', 'first', text='first'), call('protected', 'second', text='second')),
            '已完成交接',
        )
        client.model = 'test'
        tool = Tool('protected', '', {}, lambda text: received.append(text) or text, requires_confirmation=True)
        root = AgentNode('assistant', '负责调度', {'protected': tool})
        root.set_sub_agents(AgentNode('expert', '专家'))

        def confirm(items):
            self.assertEqual([item.tool_call_id for item in items], ['first', 'second'])
            self.assertFalse(received)
            return {'first': True, 'second': False}

        app = ep15.TerminalApp(root, RunOptions(client, confirm=confirm, batch_confirmations=True), None, {})
        with redirect_stdout(io.StringIO()):
            result = app.run_turn('测试交接')
        self.assertEqual(received, ['first'])
        self.assertEqual(result.context.transfer_history, ['assistant -> expert'])
        messages, _ = client.requests[-1]
        self.assertEqual([message['tool_call_id'] for message in messages if message['role'] == 'tool'],
                         ['hop', 'first', 'second'])
        self.assertIn('用户未确认', messages[-1]['content'])

    def test_new_session_and_manual_memory(self):
        client = ScriptedClient('第一答', '第二答')
        client.model = 'test'
        memory = Mock()
        memory.save.return_value = 'saved'
        app = ep15.TerminalApp(AgentNode('assistant', '负责回答'), RunOptions(client), memory, {})
        with redirect_stdout(io.StringIO()):
            first = app.run_turn('第一问')
            second = app.run_turn('第二问')
            app.command('/remember')
            self.assertEqual(len(memory.save.call_args.args[0]), 4)
            self.assertEqual(first.context.session_id, second.context.session_id)
            self.assertNotEqual(first.context.execution_id, second.context.execution_id)
            self.assertTrue(any(message.get('content') == '第一问' for message in client.requests[1][0]))
            app.command('/new')
            self.assertNotEqual(app.context.session_id, second.context.session_id)
            self.assertFalse(app.context.events)

    def test_mcp_failure_keeps_the_local_experts_available(self):
        client = ScriptedClient()
        client.model = 'test'
        memory = Mock()
        memory.tool.return_value = Tool('recall_memory', '', {}, lambda: None)
        with (patch.object(ep15, 'open_expense_toolbox', side_effect=ApiError('offline')),
              patch.object(ep15.ep13, 'settings_from', return_value=None),
              patch.object(ep15.ep11, 'TaskMemoryManager', return_value=memory),
              redirect_stderr(io.StringIO()) as errors,
              ep15.open_app(client, memory_db='unused.db') as app):
            self.assertFalse(app.features['mcp'])
            self.assertIn('read_file', app.root.tools)
            self.assertIn('recall_memory', app.root.tools)
            self.assertIn('calculator', app.root.transfer_targets()['math'].tools)
            self.assertIn('github_stars', app.root.transfer_targets()['researcher'].tools)
        self.assertIn('MCP', errors.getvalue())

    def test_multiline_input_and_approve_all(self):
        with patch('builtins.input', side_effect=['第一行\\', '第二行']):
            self.assertEqual(ep15.read_input(), '第一行\n第二行')
        pending = (PendingToolCall('first', 'tool_a', {}), PendingToolCall('next', 'tool_b', {}))
        with patch('builtins.input', return_value='a') as user, redirect_stdout(io.StringIO()):
            self.assertEqual(ep15.prompt_confirmations(pending), {'first': True, 'next': True})
            user.assert_called_once()
