import io
import json
import unittest
from unittest.mock import patch

from agent_port.ep04 import make_plan
from agent_port.gaia import evaluate
from agent_port.llm import ChatClient, json_format, messages_for


class Ep04Tests(unittest.TestCase):
    def setUp(self):
        self.client = ChatClient('test-model', base_url='http://test.invalid/v1', api_key='test')

    @patch('agent_port.llm.request_json')
    def test_both_plan_formats(self, request):
        plan = {'goal': 'Learn', 'steps': [{'index': 1, 'description': 'Practice', 'tool_hint': None}],
                'difficulty': 'Easy', 'estimated_minutes': 20}
        request.return_value = {'choices': [{'message': {'content': json.dumps(plan)}}]}
        self.assertEqual(make_plan(self.client, 'Learn'), plan)
        self.assertEqual(request.call_args.kwargs['body']['response_format']['type'], 'json_schema')
        self.assertEqual(make_plan(self.client, 'Learn', json_mode=True), plan)
        self.assertEqual(request.call_args.kwargs['body']['response_format']['type'], 'json_object')

    @patch('agent_port.llm.open_http')
    def test_stream_reads_delta(self, request):
        request.return_value = io.BytesIO(b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: [DONE]\n')
        self.assertEqual(list(self.client.stream([])), ['Hi'])

    @patch('agent_port.llm.request_json')
    def test_gaia_ignores_case(self, request):
        request.return_value = {'choices': [{'message': {'content': json.dumps({
            'final_answer': ' Paris ', 'is_solvable': True, 'unsolvable_reason': ''})}}]}
        result = evaluate([{'task_id': '1', 'Question': 'Capital?', 'Final answer': 'paris'}], self.client)
        self.assertTrue(result[0]['correct'])

    @patch.dict('os.environ', {'ZHIPU_API_KEY': 'test-key'}, clear=True)
    @patch('agent_port.llm.request_json')
    def test_zhipu_default_and_schema_compatibility(self, request):
        request.return_value = {'choices': [{'message': {'content': '{}'}}]}
        client = ChatClient()
        messages = messages_for('Test', 'Original instruction')
        client.complete(messages, response_format=json_format('test', {'type': 'object'}))
        args, sent = request.call_args
        self.assertEqual(args[0], 'https://open.bigmodel.cn/api/paas/v4/chat/completions')
        self.assertEqual(sent['headers']['Authorization'], 'Bearer test-key')
        self.assertEqual(sent['body']['model'], 'glm-4-flash-250414')
        self.assertEqual(sent['body']['response_format'], {'type': 'json_object'})
        self.assertIn('JSON Schema', sent['body']['messages'][0]['content'])
        self.assertEqual(messages[0]['content'], 'Original instruction')

    @patch.dict('os.environ', {'SDU_BASE_URL': 'https://xplt.sdu.edu.cn:4000/v1', 'SDU_API_KEY': 'sdu-test-key',
                               'ZHIPU_BASE_URL': 'https://open.bigmodel.cn/api/paas/v4',
                               'ZHIPU_API_KEY': 'zhipu-test-key'}, clear=True)
    @patch('agent_port.llm.request_json')
    def test_sdu_uses_its_own_key_model_and_json_mode(self, request):
        request.return_value = {'choices': [{'message': {'content': '{}'}}]}
        client = ChatClient()
        client.complete(messages_for('Test'), response_format=json_format('test', {'type': 'object'}))
        args, sent = request.call_args
        self.assertEqual(args[0], 'https://xplt.sdu.edu.cn:4000/v1/chat/completions')
        self.assertEqual(sent['headers']['Authorization'], 'Bearer sdu-test-key')
        self.assertEqual(sent['body']['model'], 'SDU-AI/DeepSeek-V4-Flash')
        self.assertEqual(sent['body']['response_format'], {'type': 'json_object'})
        self.assertIn('JSON Schema', sent['body']['messages'][0]['content'])

    @patch.dict('os.environ', {'SDU_BASE_URL': 'https://xplt.sdu.edu.cn:4000/v1',
                               'ZHIPU_API_KEY': 'other-provider-key'}, clear=True)
    def test_sdu_requires_its_own_key(self):
        with self.assertRaisesRegex(ValueError, 'SDU_API_KEY'):
            ChatClient()


if __name__ == '__main__':
    unittest.main()
