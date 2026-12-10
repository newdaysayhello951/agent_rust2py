import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from agent_port.__main__ import main
from agent_port.ep07 import ExecutionContext
from agent_port.ep11 import TaskMemory, TaskMemoryManager, TaskMemoryStore


RECTANGLE = {'task_summary': '计算长 8、宽 5 的矩形面积', 'approach': '通过计算器把长和宽相乘',
             'final_answer': '40', 'is_correct': True, 'error_analysis': None}


def reply(data):
    return {'content': json.dumps(data, ensure_ascii=False)}, {}


class Ep11Tests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).parent / f'.ep11-test-{uuid4().hex}'
        root.mkdir()
        self.addCleanup(root.rmdir)
        self.db = root / 'tasks.db'
        self.addCleanup(self.db.unlink, missing_ok=True)

    @patch('agent_port.__main__.load_env')
    @patch('agent_port.__main__.ChatClient')
    @patch('agent_port.ep10.connect_expenses')
    @patch('agent_port.ep11.embed_texts', return_value=[[1.0, 0.0]])
    def test_cli_saves_reopens_and_loads_experience_for_the_next_task(self, embed, connect, chat, _load_env):
        connect.return_value.__enter__.return_value.toolbox.return_value = {}
        client = chat.return_value
        call = {'id': 'calc', 'type': 'function', 'function': {'name': 'calculator', 'arguments': json.dumps({
            'operator': 'multiply', 'first_number': 8, 'second_number': 5})}}
        client.complete.side_effect = [({'tool_calls': [call]}, {}), ({'content': '40'}, {}), reply(RECTANGLE),
                                       ({'content': '54'}, {})]
        output = io.StringIO()
        with redirect_stdout(output):
            status = main(['ep11', 'agent', '长 8、宽 5 的矩形面积？', '--remember', '--memory-db', str(self.db)])
        self.assertEqual(status, 0)
        self.assertTrue(self.db.is_file())
        self.assertIn('已保存', output.getvalue())
        extraction = client.complete.call_args.args[0][-1]['content']
        self.assertIn('[工具结果 success] calculator', extraction)
        self.assertIn('[assistant] 40', extraction)

        output = io.StringIO()
        with redirect_stdout(output):
            status = main(['ep11', 'recall', '长方形占地有多大？', '--memory-db', str(self.db)])
        self.assertEqual(status, 0)
        remembered, = json.loads(output.getvalue())['results']
        self.assertEqual(remembered['final_answer'], '40')
        embed.assert_called_with(client, ['长方形占地有多大？'])

        with redirect_stdout(io.StringIO()):
            status = main(['ep11', 'agent', '新的长方形长 9、宽 6，面积多少？', '--memory-db', str(self.db)])
        self.assertEqual(status, 0)
        self.assertIn('<PAST_EXPERIENCES>', client.complete.call_args.args[0][0]['content'])
        tools = {tool['function']['name'] for tool in client.complete.call_args.kwargs['tools']}
        self.assertIn('recall_memory', tools)

    @patch('agent_port.ep11.embed_texts', return_value=[[1.0, 0.0]])
    def test_semantic_duplicate_is_skipped_but_different_outcome_is_saved(self, _embed):
        client = Mock()
        manager = TaskMemoryManager(client, self.db)
        variant = {**RECTANGLE, 'task_summary': '求 8 × 5 的长方形的面积'}
        failure = {**RECTANGLE, 'final_answer': '13', 'is_correct': False, 'error_analysis': '把长宽相加了。'}
        client.complete.side_effect = [reply(RECTANGLE), reply(variant), reply({'decision': 'SKIP', 'reason': '等价'}),
                                       reply(failure), reply({'decision': 'ADD', 'reason': '失败经验'})]
        context = ExecutionContext()
        context.add_event('user', [{'type': 'message', 'role': 'user', 'content': '算面积'}])
        self.assertIsNotNone(manager.save(context.events))
        self.assertIsNone(manager.save(context.events))
        self.assertIsNotNone(manager.save(context.events))
        records = TaskMemoryManager(client, self.db).search('长方形面积')
        self.assertEqual({(r['final_answer'], r['is_correct']) for r in records}, {('40', True), ('13', False)})

    @patch('agent_port.ep11.embed_texts', return_value=[[1.0, 0.0]])
    def test_recall_tool_ranks_persisted_vectors(self, _embed):
        store = TaskMemoryStore(self.db)
        apple = TaskMemory('数苹果', '数数', '6', True, None)
        apple_id = store.add(apple, [0.0, 1.0], 0)
        _, revision = store.read()
        rectangle = TaskMemory.from_answer(RECTANGLE)
        self.assertIsNone(store.add(rectangle, [1.0, 0.0], 0))
        rectangle_id = store.add(rectangle, [1.0, 0.0], revision)

        manager = TaskMemoryManager(Mock(), self.db)
        hits = manager.tool().execute(query='如何算长方形面积？')['results']
        self.assertEqual([hit['id'] for hit in hits], [rectangle_id])
        self.assertEqual([hit['similarity'] for hit in hits], [1.0])
        without_threshold = TaskMemoryManager(Mock(), self.db, min_similarity=-1.0)
        self.assertEqual([hit['id'] for hit in without_threshold.search('如何算长方形面积？')], [rectangle_id, apple_id])

    @patch('agent_port.ep11.embed_texts', return_value=[[0.2, 0.98]])
    def test_unrelated_question_does_not_load_a_memory_from_a_populated_store(self, _embed):
        TaskMemoryStore(self.db).add(TaskMemory.from_answer(RECTANGLE), [1.0, 0.0], 0)
        manager = TaskMemoryManager(Mock(), self.db)
        messages = [{'role': 'user', 'content': '海龟怎样呼吸？'}]
        self.assertEqual(manager.recall('海龟怎样呼吸？'), {'results': []})
        manager.inject(ExecutionContext(), messages)
        self.assertEqual(messages, [{'role': 'user', 'content': '海龟怎样呼吸？'}])

    @patch('agent_port.ep11.embed_texts', side_effect=AssertionError('empty store needs no embedding request'))
    def test_empty_lookup_and_injection_leave_the_task_alone(self, _embed):
        manager = TaskMemoryManager(Mock(), self.db)
        messages = [{'role': 'user', 'content': '一道新题'}]
        self.assertEqual(manager.search('一道新题'), [])
        manager.inject(ExecutionContext(), messages)
        self.assertEqual(messages, [{'role': 'user', 'content': '一道新题'}])
        self.assertFalse(self.db.exists())

    def test_invalid_database_does_not_break_automatic_injection(self):
        self.db.write_text('not a sqlite database', encoding='utf-8')
        manager = TaskMemoryManager(Mock(), self.db, trace=True)
        messages = [{'role': 'user', 'content': '一道新题'}]
        captured = io.StringIO()
        with redirect_stderr(captured):
            manager.inject(ExecutionContext(), messages)
        self.assertEqual(messages, [{'role': 'user', 'content': '一道新题'}])
        self.assertIn('检索失败', captured.getvalue())
