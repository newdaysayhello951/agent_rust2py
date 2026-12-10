import json
import sys
import shutil
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from agent_port import ep13
from agent_port.__main__ import parse_args
from agent_port.code_sandbox import CodeSandbox


@contextmanager
def fixture_directory():
    root = Path(__file__).resolve().parent
    path = root / f'.ep13-test-{uuid4().hex}'
    path.mkdir()
    try:
        yield path
    finally:
        if path.resolve().parent == root:
            shutil.rmtree(path)


class ScriptedClient:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.requests = []

    def complete(self, messages, *, tools):
        self.requests.append(messages)
        return {'role': 'assistant', 'tool_calls': list(next(self.replies))}, {}


def call(name, call_id, **arguments):
    return {'id': call_id, 'type': 'function',
            'function': {'name': name, 'arguments': json.dumps(arguments)}}


class Episode13Tests(unittest.TestCase):
    def test_cli_and_opt_in(self):
        self.assertEqual(parse_args(['ep13', 'sandbox']).prompt, ep13.DEFAULT_PROMPT)
        self.assertIsNone(ep13.settings_from({}))
        self.assertEqual(ep13.settings_from({'CODE_EXECUTION': 'podman'}).workspace, Path('workspace').resolve())
        with self.assertRaisesRegex(ValueError, '单独'):
            ep13.settings_from({'CODE_EXECUTION': 'podman', 'SANDBOX_WORKSPACE': '.'})

    def test_run_command_exposes_workspace_and_read_only_skills(self):
        sandbox = CodeSandbox(Path('workspace').resolve(), Path('skills').resolve(), Mock())
        sandbox.engine, sandbox.engine_prefix, sandbox.name = 'podman', ['podman'], 'ep13-test'
        args = sandbox.command()
        self.assertIn('--network=none', args)
        self.assertIn('--read-only', args)
        mounts = [args[i + 1] for i, value in enumerate(args) if value == '--mount']
        self.assertEqual(len(mounts), 2)
        self.assertTrue(mounts[0].endswith('/workspace'))
        self.assertTrue(mounts[1].endswith('/skills,ro'))

    def test_runner_persists_variables_and_uses_only_the_registered_bridge(self):
        runner = Path(__file__).resolve().parents[1] / 'sandbox' / 'runner.py'
        wikipedia = Mock(return_value=['old text'])
        with (fixture_directory() as folder,
              patch('agent_port.code_sandbox.shutil.which', return_value=str(Path(folder) / 'mock-podman')),
              patch.object(CodeSandbox, 'command', return_value=[sys.executable, '-u', str(runner)]),
              CodeSandbox(Path(folder), None, wikipedia) as sandbox):
            first = sandbox.execute_python("import os\nx = 19\nos.write(1, b'native output')\nprint('hello')")
            self.assertIn('hello', first['stdout'])
            self.assertIn('native output', first['stdout'])
            self.assertEqual(sandbox.execute_python('x + 23')['value'], '42')
            self.assertEqual(sandbox.execute_python('1 / 0')['error']['name'], 'ZeroDivisionError')
            history = sandbox.execute_python(
                "_call_tool('get_wikipedia_revisions', {'title': 'Python', 'before_date': '2024-01-01T00:00:00Z'})"
            )
            self.assertEqual(history['value'], "['old text']")
            denied = sandbox.execute_python("_call_tool('unregistered', {'url': 'https://example.com'})")
            self.assertEqual(denied['error']['name'], 'RuntimeError')
            wikipedia.assert_called_once()

    def test_confirmed_code_result_reaches_model_before_final_answer(self):
        sandbox = Mock()
        sandbox.execute_python.return_value = {'value': '42', 'stdout': '', 'stderr': '', 'error': None}
        toolsets = ep13.build_code_tools(sandbox), ep13.INSTRUCTIONS
        client = ScriptedClient((call('execute_python', 'run', code='6 * 7'),
                                 call('final_answer', 'premature', text='我的猜测')),
                                (call('final_answer', 'final', text='实测 42'),))
        with patch.object(ep13, 'open_tools', return_value=nullcontext(toolsets)):
            result = ep13.run_sandbox(client, '算一下 6×7', settings=None,
                                      confirm=lambda pending: {'run': len(pending) == 1})
        sandbox.execute_python.assert_called_once_with(code='6 * 7')
        self.assertEqual(result.output, '实测 42')
        tool_replies = [json.loads(message['content']) for message in client.requests[1] if message['role'] == 'tool']
        self.assertEqual(tool_replies[0]['value'], '42')
        self.assertIn('单独调用', tool_replies[1]['error'])

    def test_refused_execution_never_reaches_backend(self):
        sandbox = Mock()
        toolsets = ep13.build_code_tools(sandbox), ep13.INSTRUCTIONS
        client = ScriptedClient((call('bash_tool', 'run', command='echo 42'),),
                                (call('final_answer', 'final', text='实际操作未获确认'),))
        with patch.object(ep13, 'open_tools', return_value=nullcontext(toolsets)):
            result = ep13.run_sandbox(client, '跑一个命令', settings=None, confirm=lambda pending: {'run': False})
        sandbox.run_bash.assert_not_called()
        self.assertIn('未获确认', result.output)
        tool_result = next(message for message in client.requests[1] if message['role'] == 'tool')
        self.assertIn('用户未确认', json.loads(tool_result['content'])['error'])

    def test_upload_limited_to_configured_root_and_workspace(self):
        sandbox = Mock()
        with fixture_directory() as folder:
            root = Path(folder) / 'inputs'
            root.mkdir()
            (root / 'data.csv').write_bytes(b'a,b\n1,2\n')
            (root / '.env').write_bytes(b'private')
            outside = root.parent / 'other.txt'
            outside.write_bytes(b'other')
            self.assertNotIn('upload_file', ep13.build_code_tools(sandbox))
            upload = ep13.build_code_tools(sandbox, root)['upload_file']
            self.assertTrue(upload.requires_confirmation)
            upload.execute('data.csv', '/workspace/in/data.csv')
            sandbox.upload.assert_called_once_with('in/data.csv', b'a,b\n1,2\n')
            for source, destination in [(str(outside), None), ('.env', None), ('data.csv', '../escape')]:
                with self.subTest(source=source, destination=destination), self.assertRaises(ValueError):
                    upload.execute(source, destination)
            self.assertEqual(sandbox.upload.call_count, 1)

    def test_skill_metadata_is_listed_and_body_is_loaded_on_demand(self):
        with fixture_directory() as folder:
            root = Path(folder)
            skill = root / 'pdf-tools'
            skill.mkdir()
            (skill / 'SKILL.md').write_text(
                '---\nname: pdf\ndescription: Read PDFs: extract text\n---\nPrivate procedure\n', encoding='utf-8'
            )
            prompt = ep13.skill_prompt(root)
        self.assertIn('Read PDFs: extract text', prompt)
        self.assertIn('/skills/pdf-tools/SKILL.md', prompt)
        self.assertNotIn('Private procedure', prompt)

    def test_wikipedia_api_uses_fixed_endpoint_and_pre_date_query(self):
        response = Mock()
        response.read.return_value = b'{"query":{"pages":[{"revisions":[{"slots":{"main":{"content":"old"}}}]}]}}'
        with patch.object(ep13, 'build_opener') as opener:
            opener.return_value.open.return_value = nullcontext(response)
            revisions = ep13.wikipedia_revisions('Python', '2024-01-01T00:00:00Z', language='zh', output='content')
            request = opener.return_value.open.call_args.args[0]
            self.assertEqual(revisions, ['old'])
            self.assertTrue(request.full_url.startswith('https://zh.wikipedia.org/w/api.php?'))
            self.assertIn('rvdir=older', request.full_url)
            with self.assertRaises(ValueError):
                ep13.wikipedia_revisions('Python', '2024-01-01T00:00:00Z', language='not.wikipedia.org')
            opener.assert_called_once()
