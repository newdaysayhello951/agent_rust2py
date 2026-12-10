import os
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode

from .http import ApiError, request_json
from .llm import json_format, messages_for, object_schema, parse_object

GAIA_SCHEMA = object_schema({'is_solvable': {'type': 'boolean'}, 'unsolvable_reason': {'type': 'string'},
                             'final_answer': {'type': 'string'}})
SYSTEM = ('回答 GAIA 测试问题。能解答时给出尽量简短的最终答案。数字采用纯数字，'
          '题目要求列出多个答案时用逗号分隔。无法解答时说明原因。')


def load_level1(limit=10, offset=0):
    if not 1 <= limit <= 100 or offset < 0:
        raise ValueError('GAIA 的 limit 必须在 1 到 100 之间，offset 至少为 0。')
    token = os.getenv('HF_TOKEN')
    if not token:
        raise ValueError('GAIA 需要已获得数据集访问权的 HF_TOKEN。')
    query = urlencode({'dataset': 'gaia-benchmark/GAIA', 'config': '2023_level1', 'split': 'validation',
                       'length': limit, 'offset': offset})
    data = request_json(f'https://datasets-server.huggingface.co/rows?{query}',
                        headers={'Authorization': f'Bearer {token}'}, attempts=3)
    return [entry['row'] for entry in data['rows']]


def validate_answer(data):
    if (not isinstance(data, dict) or not isinstance(data.get('final_answer'), str)
            or type(data.get('is_solvable')) is not bool or not isinstance(data.get('unsolvable_reason'), str)):
        raise ValueError('GAIA 输出字段类型无效。')
    return {name: data[name] for name in GAIA_SCHEMA['properties']}


def evaluate(rows, client, *, jobs=4, solve=None):
    response_format = json_format('gaia_output', GAIA_SCHEMA)

    def evaluate_one(row):
        result = {'task_id': row['task_id'], 'answer': row['Final answer'], 'correct': False}
        try:
            if solve is None:
                message, _ = client.complete(messages_for(row['Question'], SYSTEM), response_format=response_format)
                data = parse_object(message.get('content'))
            else:
                data = solve(row['Question'])
            data = validate_answer(data)
            answer = data['final_answer']
            result.update(data, correct=bool(answer.strip()) and answer.strip().casefold() == row['Final answer'].strip().casefold())
        except (ApiError, KeyError, ValueError, RuntimeError) as exc:
            result['error'] = str(exc)
        return result

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(evaluate_one, rows))
