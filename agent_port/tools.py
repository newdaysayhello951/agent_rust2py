import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from operator import add, mul, sub, truediv

from .http import ApiError, request_json
from .llm import object_schema


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    execute: Callable[..., object]
    accepts_context: bool = False
    requires_confirmation: bool = False

    def definition(self):
        return {
            'type': 'function',
            'function': {'name': self.name, 'description': self.description, 'parameters': self.parameters},
        }


OPERATIONS = {'add': add, 'subtract': sub, 'multiply': mul, 'divide': truediv}
SEARCH_TOPICS = ('general', 'news', 'finance')
TIME_RANGES = ('day', 'week', 'month', 'year')


def calculate(operator, first_number, second_number):
    if not isinstance(operator, str) or operator not in OPERATIONS:
        raise ValueError('计算器支持 add、subtract、multiply 和 divide。')
    for value in (first_number, second_number):
        if type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)):
            raise ValueError('计算器的两个参数都必须是有限数字。')
    if operator == 'divide' and second_number == 0:
        raise ValueError('除数不能为零。')
    result = OPERATIONS[operator](first_number, second_number)
    if type(result) is float and not math.isfinite(result):
        raise ValueError('计算结果超出了可表示范围。')
    return result


def web_search(query, max_results=2, topic='general', time_range=None):
    if not isinstance(query, str) or not query.strip():
        raise ValueError('搜索关键词不能为空。')
    if type(max_results) is not int or not 0 <= max_results <= 20:
        raise ValueError('max_results 必须是 0 到 20 之间的整数。')
    if topic not in SEARCH_TOPICS:
        raise ValueError('topic 必须是 general、news 或 finance。')
    if time_range is not None and time_range not in TIME_RANGES:
        raise ValueError('time_range 必须是 day、week、month 或 year。')
    key = os.getenv('TAVILY_API_KEY')
    if not key:
        raise ValueError('网页搜索需要在 .env 中配置 TAVILY_API_KEY。')

    body = {'query': query, 'max_results': max_results, 'topic': topic,
            'search_depth': 'advanced', 'include_answer': True}
    if time_range is not None:
        body['time_range'] = time_range
    data = request_json('https://api.tavily.com/search', method='POST', body=body,
                        headers={'Authorization': f'Bearer {key}'}, timeout=30)
    if not isinstance(data, dict) or not isinstance(data.get('results'), list):
        raise ApiError('Tavily 响应缺少搜索结果。')
    output = {'results': [{field: row[field] for field in ('title', 'url', 'content')}
                          for row in data['results']]}
    if data.get('answer') is not None:
        output['answer'] = data['answer']
    return output


def build_toolbox():
    calculator = Tool(
        'calculator', 'Add, subtract, multiply or divide two numbers.',
        object_schema({
            'operator': {'type': 'string', 'enum': list(OPERATIONS)},
            'first_number': {'type': 'number'},
            'second_number': {'type': 'number'},
        }),
        calculate,
    )
    search = Tool(
        'web_search', 'Use Tavily to look up current information on the public web.',
        object_schema({
            'query': {'type': 'string', 'description': 'Search terms to send to Tavily.'},
            'max_results': {'type': 'integer', 'minimum': 0, 'maximum': 20, 'default': 2},
            'topic': {'type': 'string', 'enum': list(SEARCH_TOPICS), 'default': 'general'},
            'time_range': {'type': 'string', 'enum': list(TIME_RANGES)},
        }, required=['query']),
        web_search,
    )
    return {tool.name: tool for tool in (calculator, search)}
