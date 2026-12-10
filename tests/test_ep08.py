import io
import json
import shutil
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from ssl import SSLCertVerificationError
from unittest.mock import Mock, patch
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
from zipfile import ZipFile

from agent_port.__main__ import main
from agent_port.ep07 import Agent
from agent_port.ep08 import build_search_toolbox, confirm_delete, evaluate_gaia, run_rag, search_compressor
from agent_port.file_explorer import FileExplorer
from agent_port.http import ApiError, post_json_with_windows_tls
from agent_port.knowledge_base import embed_texts, fixed_length_chunking, vector_search
from agent_port.llm import ChatClient, configured_model, object_schema
from agent_port.tools import Tool


TEST_DIRECTORY = Path(__file__).resolve().parent
SEARCH_FEED = b'''<rss version="2.0"><channel>
<item><title> Example &amp; Reference </title><link>https://example.com/reference</link>
<description>Example documentation.</description></item>
<item><title>Duplicate</title><link>https://example.com/reference</link></item>
<item><title>Other</title><link>https://example.com/other</link><description>Other result.</description></item>
</channel></rss>'''


@contextmanager
def fixture_directory():
    path = TEST_DIRECTORY / f'.ep08-test-{uuid4().hex}'
    path.mkdir()
    try:
        yield path
    finally:
        if path.resolve().parent == TEST_DIRECTORY:
            shutil.rmtree(path)


def call(call_id, name, **arguments):
    return {'id': call_id, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(arguments)}}


class Ep08Tests(unittest.TestCase):
    @patch('agent_port.__main__.load_env')
    @patch('agent_port.__main__.ChatClient', side_effect=AssertionError('Direct search should not initialize chat'))
    @patch('agent_port.web_search.open_http')
    def test_search_command_reads_the_public_feed_without_a_key(self, request, _client, _load_env):
        request.return_value = io.BytesIO(SEARCH_FEED)
        output = io.StringIO()
        with redirect_stdout(output):
            status = main(['ep08', 'search', '示例资料', '--limit', '2'])
        self.assertEqual(status, 0)
        results = json.loads(output.getvalue())['results']
        self.assertEqual([row['title'] for row in results], ['Example & Reference', 'Other'])
        url = urlsplit(request.call_args.args[0])
        self.assertEqual(url.hostname, 'www.bing.com')
        self.assertEqual(parse_qs(url.query), {'q': ['示例资料'], 'format': ['rss']})
        self.assertNotIn('Authorization', request.call_args.kwargs['headers'])

    @patch('agent_port.web_search.open_http')
    @patch('agent_port.ep08.embed_texts')
    def test_agent_tool_and_web_rag_use_the_public_feed(self, embed, request):
        request.side_effect = [io.BytesIO(SEARCH_FEED), io.BytesIO(SEARCH_FEED)]
        tool = build_search_toolbox()['web_search']
        self.assertEqual(tool.execute(query='reference', max_results=1)['results'][0]['content'],
                         'Example documentation.')
        embed.return_value = [[1, 0], [1, 0], [0, 1]]
        result = run_rag(Mock(), 'reference')
        self.assertEqual(result['hits'][0]['url'], 'https://example.com/reference')
        self.assertEqual(result['hits'][0]['content'], 'Example documentation.')
        self.assertEqual(request.call_count, 2)

    @patch('agent_port.web_search.open_http')
    @patch('agent_port.ep08.embed_texts')
    def test_web_rag_retries_unrelated_chinese_results_with_shorter_query(self, embed, request):
        campus_feed = '''<rss><channel><item><title>山东大学（青岛）</title>
        <link>https://example.com/campus</link><description>山东大学青岛校区简介</description>
        </item></channel></rss>'''.encode()
        embed.return_value = [[1, 0], [1, 0]]
        cases = [('山东大学 青岛校区 校区简介 教学院部', '山东大学 青岛校区'),
                 ('山东大学青岛校区 学院', '山东大学青岛校区')]
        for query, shorter_query in cases:
            with self.subTest(query=query):
                request.reset_mock()
                request.side_effect = [io.BytesIO(SEARCH_FEED), io.BytesIO(campus_feed)]

                result = run_rag(Mock(), query)

                sent_queries = [parse_qs(urlsplit(call.args[0]).query)['q'][0] for call in request.call_args_list]
                self.assertEqual(sent_queries, [query, shorter_query])
                self.assertEqual(embed.call_args.args[1][0], query)
                self.assertEqual(result['hits'][0]['url'], 'https://example.com/campus')

    def test_unicode_chunks_and_ranking(self):
        self.assertEqual(fixed_length_chunking('一二三四五六七', 3, 1), ['一二三', '三四五', '五六七'])
        embed = Mock(return_value=[[1, 0], [0, 1], [1, 0]])
        hits = vector_search('查询', ['不相关', '最相关'], embed, top_k=1)
        self.assertEqual([(hit.text, hit.similarity) for hit in hits], [('最相关', 1.0)])
        embed.assert_called_once_with(['查询', '不相关', '最相关'])

    @patch.dict('os.environ', {'EMBEDDING_MODEL': 'embed-model', 'EMBEDDING_BASE_URL': 'https://embed.example/v1',
                               'EMBEDDING_API_KEY': 'embed-key'}, clear=True)
    @patch('agent_port.knowledge_base.EMBEDDING_BATCH_SIZE', 2)
    @patch('agent_port.knowledge_base.request_json')
    def test_embedding_api_preserves_input_order_and_provider_key(self, request):
        client = ChatClient('chat-model', base_url='https://chat.example/v1', api_key='chat-key')
        request.side_effect = [
            {'data': [{'index': 1, 'embedding': [0, 1]}, {'index': 0, 'embedding': [1, 0]}]},
            {'data': [{'index': 0, 'embedding': [1, 1]}]},
        ]
        self.assertEqual(embed_texts(client, ['question', 'document', 'extra']), [[1, 0], [0, 1], [1, 1]])
        args, sent = request.call_args_list[0]
        self.assertEqual(args[0], 'https://embed.example/v1/embeddings')
        self.assertEqual(sent['headers']['Authorization'], 'Bearer embed-key')
        self.assertEqual(request.call_args.kwargs['body']['input'], ['extra'])

    @patch.dict('os.environ', {'EMBEDDING_MODEL': 'embed-model'}, clear=True)
    @patch('agent_port.knowledge_base.platform', 'win32')
    @patch('agent_port.knowledge_base.post_json_with_windows_tls')
    @patch('agent_port.knowledge_base.request_json')
    def test_windows_embedding_falls_back_only_on_certificate_errors(self, request, windows):
        client = ChatClient('chat-model', base_url='https://embed.example/v1', api_key='test-key')
        tls_error = ApiError('certificate validation failed')
        tls_error.__cause__ = URLError(SSLCertVerificationError(1, 'untrusted issuer'))
        request.side_effect = tls_error
        windows.return_value = {'data': [{'index': 0, 'embedding': [1, 0]}]}

        self.assertEqual(embed_texts(client, ['question']), [[1, 0]])
        windows.assert_called_once_with('https://embed.example/v1/embeddings',
                                        headers={'Authorization': 'Bearer test-key'},
                                        body={'model': 'embed-model', 'input': ['question']})

        request.side_effect = ApiError('HTTP 401', status=401)
        windows.reset_mock()
        with self.assertRaisesRegex(ApiError, '401'):
            embed_texts(client, ['question'])
        windows.assert_not_called()

    @patch('agent_port.http.subprocess.run')
    def test_windows_tls_sends_secrets_over_stdin_and_rejects_redirects(self, run):
        run.return_value = Mock(returncode=0, stdout=b'{"data": []}\n200')
        url = 'https://embed.example/v1/embeddings'
        headers = {'Authorization': 'Bearer test-key'}
        self.assertEqual(post_json_with_windows_tls(url, headers=headers, body={'input': ['文本']}), {'data': []})
        command = run.call_args.args[0]
        self.assertNotIn('test-key', ' '.join(command))
        self.assertNotIn('--insecure', command)
        self.assertNotIn('--location', command)
        self.assertIn(b'Bearer test-key', run.call_args.kwargs['input'])

        run.return_value.stdout = b'\n302'
        with self.assertRaisesRegex(ApiError, '302'):
            post_json_with_windows_tls(url, headers=headers, body={})

    @patch.dict('os.environ', {'EMBEDDING_MODEL': 'embedding-3',
                               'EMBEDDING_BASE_URL': 'https://open.bigmodel.cn/api/paas/v4',
                               'ZHIPU_API_KEY': 'known-provider-key'}, clear=True)
    def test_existing_key_is_reused_for_its_configured_provider(self):
        client = ChatClient('chat-model', base_url='https://chat.example/v1', api_key='chat-key')
        self.assertEqual(configured_model(client, 'EMBEDDING')[2], {'Authorization': 'Bearer known-provider-key'})
        with patch.dict('os.environ', {'EMBEDDING_BASE_URL': 'https://other.example/v1'}):
            with self.assertRaisesRegex(ValueError, 'EMBEDDING_API_KEY'):
                configured_model(client, 'EMBEDDING')

    @patch('agent_port.ep08.embed_texts')
    def test_search_callback_passes_shorter_results_with_citations(self, embed):
        client = Mock()
        rows = [{'title': 'Keyboard reference', 'url': 'https://example.com/keyboard', 'content': 'keyboard ' * 300},
                {'title': 'Other', 'url': 'https://example.com/other', 'content': 'other ' * 100}]
        client.complete.side_effect = [({'tool_calls': [call('search', 'web_search', query='keyboard')]}, {}),
                                       ({'content': 'Answer based on the source.'}, {})]
        embed.side_effect = lambda _client, texts: [[1, 0] if 'keyboard' in text.casefold() else [0, 1] for text in texts]
        search = Tool('web_search', 'Search', object_schema({'query': {'type': 'string'}}),
                      lambda query: {'results': rows})
        result = Agent(client, {'web_search': search}, after_tool=(search_compressor(client),)).run('Find keyboard docs')
        content = client.complete.call_args.args[0][-1]['content']
        compressed_result = json.loads(content)
        self.assertEqual(compressed_result['retrieved_result_count'], len(rows))
        compressed = compressed_result['results']
        self.assertEqual(len(compressed), 3)
        self.assertTrue(all(row['url'] == rows[0]['url'] for row in compressed))
        self.assertLess(len(content), len(json.dumps({'results': rows})))
        self.assertEqual(result.context.events[2].content[0]['content'], content)

    def test_zip_text_csv_and_delete_confirmation(self):
        with fixture_directory() as root:
            with ZipFile(root / 'docs.zip', 'w') as archive:
                archive.writestr('team/notes.txt', 'first\nsecond\n')
                archive.writestr('team/people.csv', 'name,role\nAda,Developer\n')
            explorer = FileExplorer(root, Mock())
            self.assertIn('docs/', explorer.unzip_file('docs.zip'))
            self.assertIn('team/', explorer.list_files('docs'))
            self.assertEqual(explorer.read_file('docs/team/notes.txt', 2, 2), '   2 | second')
            self.assertIn('| Ada | Developer |', explorer.read_file('docs/team/people.csv'))
            with self.assertRaisesRegex(ValueError, '超出指定的探索目录'):
                explorer.resolve_path(root.parent)
            with self.assertRaisesRegex(ValueError, '尚未存在'):
                explorer.unzip_file('docs.zip')

            client = Mock()
            agent = Agent(client, explorer.toolbox(), before_tool=(confirm_delete,))
            delete = ({'tool_calls': [call('delete', 'delete_file', file_path='docs/team/notes.txt')]}, {})
            client.complete.side_effect = [delete, ({'content': 'Deletion was refused.'}, {})]
            with patch('builtins.input', return_value='n'):
                result = agent.run('Delete the test file')
            self.assertEqual(result.context.events[2].content[0]['status'], 'error')
            self.assertTrue((root / 'docs/team/notes.txt').exists())

            client.complete.side_effect = [delete, ({'content': 'Deleted.'}, {})]
            with patch('builtins.input', return_value='y'):
                result = agent.run('Delete the test file')
            self.assertEqual(result.context.events[2].content[0]['status'], 'success')
            self.assertFalse((root / 'docs/team/notes.txt').exists())

    @patch.dict('os.environ', {'VISION_MODEL': 'vision-model'}, clear=True)
    @patch('agent_port.file_explorer.request_json')
    def test_read_image_uses_vision_model(self, request):
        client = ChatClient('chat-model', base_url='https://chat.example/v1', api_key='chat-key')
        request.return_value = {'choices': [{'message': {'content': 'A test image.'}}]}
        with fixture_directory() as root:
            (root / 'sample.png').write_bytes(b'sample')
            answer = FileExplorer(root, client).read_image('sample.png', 'What is shown?')
        self.assertEqual(answer, 'A test image.')
        body = request.call_args.kwargs['body']
        self.assertEqual(body['model'], 'vision-model')
        self.assertTrue(body['messages'][0]['content'][1]['image_url']['url'].startswith('data:image/png;base64,'))

    @patch('agent_port.__main__.load_env')
    @patch('agent_port.__main__.ChatClient')
    @patch('agent_port.ep08.embed_texts')
    def test_local_rag_through_cli(self, embed, _client, _load_env):
        embed.return_value = [[1, 0], [1, 0]]
        output = io.StringIO()
        with fixture_directory() as root:
            source = root / 'notes.txt'
            source.write_text('The meeting is on Friday.', encoding='utf-8')
            with redirect_stdout(output):
                status = main(['ep08', 'rag', 'When is the meeting?', '--file', str(source)])
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(output.getvalue())['hits'][0]['content'], 'The meeting is on Friday.')

    def test_gaia_compares_plain_and_structured_tool_runs(self):
        client = Mock(model='test-chat')
        answer = {'is_solvable': True, 'unsolvable_reason': '', 'final_answer': '42'}
        client.complete.side_effect = [
            ({'content': json.dumps(answer)}, {}),
            ({'tool_calls': [call('calc', 'calculator', operator='add', first_number=20, second_number=22)]}, {}),
            ({'tool_calls': [call('final', 'final_answer', **answer)]}, {}),
        ]
        result = evaluate_gaia(client, [{'task_id': 'one', 'Question': '20+22?', 'Final answer': '42'}])
        self.assertEqual(result['without_tools']['correct'], 1)
        self.assertEqual(result['with_tools']['correct'], 1)
        self.assertEqual(client.complete.call_args.args[0][-1]['content'], '42')


if __name__ == '__main__':
    unittest.main()
