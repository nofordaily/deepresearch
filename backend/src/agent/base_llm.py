from pathlib import Path


import json
import re
from contextvars import ContextVar
from datetime import date

from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv

if __package__:
    from .prompt import keyword_prompt
    from .prompt import reflection_prompt
    from .prompt import report_prompt
    from .prompt import search_prompt
else:
    from prompt import keyword_prompt
    from prompt import reflection_prompt
    from prompt import report_prompt
    from prompt import search_prompt

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
# dp_api_key = os.getenv("dp")
# dp_url = "https://api.deepseek.com"

# dp = ChatOpenAI(
#     model = "deepseek-flash",
#     api_key=dp_api_key,
#     base_url=dp_url,
#     temperature=0.7,
# )
#阿里云版
dp = ChatOpenAI(
    model = "deepseek-v4.1-flash",
    api_key= os.getenv("aliyun"),
    base_url= os.getenv("aliyun_base_url"),
    temperature=0.7,
)



import os
import dashscope
from dashscope import DashScopeError

client = dashscope.Client(
    api_key=os.getenv("aliyun"))
# try:
#     response = client.apps.completions.create(
#         app_id= os.getenv("search_id_aliyun"),
#         prompt='你是谁？')
#     print(response.text)
# except DashScopeError as e:
#     print(f'request_id={e.request_id}')
#     print(f'code={e.code}')
#     print(f'message={e.message}')
#     print(f'请参考文档：https://help.aliyun.com/zh/model-studio/developer-reference/error-code')


# response = dp.invoke("你好").content
# print(response)


_KEYWORD_PAIR_PROMPT = keyword_prompt.split("# Output Format", 1)[0] + """# Output Format
请直接输出一个 JSON 对象。`items` 数组中的每一项都要包含 `query`（搜索关键词）
和 `rationale`（选择该关键词的具体理由）。两个字段都必须是非空字符串。

{
  "items": [
    {"query": "动力电池回收率", "rationale": "用于评估退役电池的资源回收成效"},
    {"query": "动力电池回收政策", "rationale": "用于了解回收企业面临的监管要求"}
  ]
}

# Context
{research_topic}

# Output
"""


def keyword_generate_agent(research_topic: str, number_queries: int) -> list[list[str]]:
    """返回 [关键词列表, 理由列表]，相同索引表示同一条搜索建议。"""
    if number_queries < 0:
        raise ValueError("number_queries 不能为负数")
    if number_queries == 0:
        return [[], []]

    # 保留提示词中 JSON 示例的花括号，最后插入用户提供的主题。
    prompt = (
        _KEYWORD_PAIR_PROMPT.replace("{number_queries}", str(number_queries))
        .replace("{current_date}", date.today().isoformat())
        .replace("{research_topic}", research_topic)
    )
    response = dp.invoke(prompt, response_format={"type": "json_object"})
    if not isinstance(response.content, str) or not response.content.strip():
        raise ValueError("关键词生成模型未返回 JSON 文本")

    result = json.loads(response.content)
    items = result.get("items") if isinstance(result, dict) else None
    if not isinstance(items, list):
        raise ValueError("关键词生成模型的 items 字段必须是列表")

    queries: list[str] = []
    reasons: list[str] = []
    for item in items[:number_queries]:
        if not isinstance(item, dict):
            raise ValueError("关键词生成模型的 items 元素必须是对象")
        query = item.get("query")
        reason = item.get("rationale")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("关键词生成模型的 query 字段必须是非空字符串")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("关键词生成模型的 rationale 字段必须是非空字符串")
        queries.append(query)
        reasons.append(reason)

    return [queries, reasons]


def _unwrap_response_text(text: str) -> str:
    text = text.strip()
    fenced = re.fullmatch(
        r"```(?:json|text)?[ \t]*\r?\n(.*?)\r?\n```", text, re.IGNORECASE | re.DOTALL
    )
    return fenced[1].strip() if fenced else text


def _parse_web_search_results(text: str) -> list[dict[str, str]]:
    payload = json.loads(_unwrap_response_text(text))
    if isinstance(payload, dict) and isinstance(payload.get("result"), dict):
        tool_result = payload["result"]
        if tool_result.get("isError") is True:
            raise ValueError("百炼 WebSearch 工具返回错误")

        blocks = tool_result.get("content")
        if not isinstance(blocks, list) or not blocks:
            raise ValueError("百炼 WebSearch 缺少搜索结果内容")

        pages = []
        for block in blocks:
            if not isinstance(block, dict) or not isinstance(block.get("text"), str):
                raise ValueError("百炼 WebSearch 的结果内容缺少 text 字段")
            content = json.loads(_unwrap_response_text(block["text"]))
            if not isinstance(content, dict) or not isinstance(content.get("pages"), list):
                raise ValueError("百炼 WebSearch 的结果内容缺少 pages 列表")
            pages.extend(content["pages"])
        payload = pages

    if not isinstance(payload, list) or any(
        not isinstance(item, dict)
        or not all(isinstance(item.get(field), str) for field in ("snippet", "url", "title"))
        for item in payload
    ):
        raise ValueError("百炼 WebSearch 必须返回包含 snippet、url、title 的 JSON 数组")
    return payload


search_result_id = ContextVar("search_result_id", default="1")


def search_summary_agent(keyword: str) -> list[list[list[str]]]:
    """返回 [逐页摘要列表, 逐页 URL 列表]，每页对应一个单元素列表。"""
    keyword = keyword.strip()
    if not keyword:
        raise ValueError("搜索关键词不能为空")

    app_id = os.getenv("search_id_aliyun")
    if not app_id:
        raise RuntimeError("缺少百炼 WebSearch 应用配置 search_id_aliyun")

    search_response = client.apps.completions.create(
        app_id=app_id,
        # prompt=(
        #     f"请使用 WebSearch 搜索关键词：{json.dumps(keyword, ensure_ascii=False)}。\n"
        #     "仅返回 JSON 数组，每项包含 snippet（搜索结果片段）、url（原始链接）和 title（网页标题）。"
        #     "保留搜索到的原文和来源链接。无搜索结果时返回 []。"
        # ),
        prompt=keyword,
    )
    if not isinstance(search_response.text, str) or not search_response.text.strip():
        raise ValueError("百炼 WebSearch 未返回搜索结果文本")

    # results = json.loads(_unwrap_response_text(search_response.text))
    # if not isinstance(results, list) or any(
    #     not isinstance(item, dict)
    #     or not all(isinstance(item.get(field), str) for field in ("snippet", "url", "title"))
    #     for item in results
    # ):
    #     raise ValueError("百炼 WebSearch 必须返回包含 snippet、url、title 的 JSON 数组")
    results = _parse_web_search_results(search_response.text)

    summaries: list[list[str]] = []
    summary_urls: list[list[str]] = []
    current_date = date.today().isoformat()
    for result_id, result in enumerate(results, start=int(search_result_id.get())):
        values = {
            "current_date": current_date,
            "query": keyword,
            "web_search_result": json.dumps([result], ensure_ascii=False),
        }
        prompt = re.sub(
            r"\{(current_date|query|web_search_result)\}",
            lambda match: values[match[1]],
            search_prompt,
        )
        response = dp.invoke(prompt)
        summary = _unwrap_response_text(response.content) if isinstance(response.content, str) else ""
        if not summary:
            raise ValueError(f"DeepSeek 未返回第 {result_id} 个网页的摘要文本")

        source_url = result["url"].strip()
        summaries.append([f"id：{result_id} {summary} url：{source_url}"])
        summary_urls.append([f"id：{result_id} url：{source_url}"])

    return [summaries, summary_urls]


def reflection_agent(
    quary: str, summary: list[list[list[str]]] | list[str], keyword_top_line: int
) -> list[list[str]]:
    """根据当前摘要评估资料覆盖度，并提供补搜关键词和对应原因。"""
    if keyword_top_line < 0:
        raise ValueError("keyword_top_line 不能为负数")

    summary_texts: list[str] = []
    for keyword_summaries in summary:
        if isinstance(keyword_summaries, str):
            summary_texts.append(keyword_summaries)
        else:
            for page_summary in keyword_summaries:
                summary_texts.extend(page_summary)

    values = {
        "research_topic": quary,
        "current_date": date.today().isoformat(),
        "number_queries": str(keyword_top_line),
        "summaries": "\n\n".join(summary_texts),
    }
    prompt = re.sub(
        r"\{(research_topic|current_date|number_queries|summaries)\}",
        lambda match: values[match[1]],
        reflection_prompt,
    )
    response = dp.invoke(prompt, response_format={"type": "json_object"})
    if not isinstance(response.content, str) or not response.content.strip():
        raise ValueError("反思模型未返回 JSON 文本")

    result = json.loads(_unwrap_response_text(response.content))
    if not isinstance(result, dict) or not isinstance(result.get("is_sufficient"), bool):
        raise ValueError("反思模型的 is_sufficient 字段必须是布尔值")

    if result["is_sufficient"]:
        return [[], []]

    queries = result.get("follow_up_queries")
    reasons = result.get("reason")
    if not isinstance(queries, list) or not isinstance(reasons, list):
        raise ValueError("反思模型的 follow_up_queries 和 reason 字段必须是列表")
    if len(queries) != len(reasons) or any(
        not isinstance(item, str) or not item.strip() for item in (*queries, *reasons)
    ):
        raise ValueError("反思模型的补搜关键词和原因必须是数量相等的非空字符串列表")
    return [queries[:keyword_top_line], reasons[:keyword_top_line]]


def report_agent(quary: str, summary: list[str]) -> AIMessage:
    """根据研究主题和现有摘要生成 Markdown 研报。"""
    prompt = report_prompt.format(
        research_topic=quary,
        summaries="\n\n".join(summary),
        current_date=date.today().isoformat(),
    )
    response = dp.invoke(prompt)
    if not isinstance(response, AIMessage):
        raise TypeError("研报模型未返回 AIMessage")
    return response
