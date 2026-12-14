"""Compare plain keywords and the existing long WebSearch prompt against the same app."""

import json
import re
from pathlib import Path

import dashscope
import httpx
from dotenv import dotenv_values


DIRECTORY = Path(__file__).resolve().parent
KEYWORDS = ("当前中国就业形势", "Python pathlib Path.rename Windows")


def existing_prompt(keyword: str) -> str:
    return (
        f"请使用 WebSearch 搜索关键词：{json.dumps(keyword, ensure_ascii=False)}。\n"
        "仅返回 JSON 数组，每项包含 snippet（搜索结果片段）、url（原始链接）和 title（网页标题）。"
        "保留搜索到的原文和来源链接。无搜索结果时返回 []。"
    )


def decode(text: str):
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, re.I | re.S)
    return json.loads(fenced[1] if fenced else text)


def extract_pages(response) -> tuple[list[dict], dict]:
    body = decode(response.text)
    metadata = {"has_thoughts": bool(response.thoughts)}
    if isinstance(body, list):
        return body, metadata

    result = body["result"]
    if result.get("isError"):
        raise ValueError("WebSearch returned a tool error")

    pages = []
    metadata["tool_payload_fields"] = []
    for block in result["content"]:
        data = decode(block["text"])
        metadata["tool_payload_fields"].append(sorted(data))
        for field in ("query", "queries", "search_query"):
            if field in data:
                metadata[field] = data[field]
        pages.extend(data["pages"])
    return pages, metadata


def main() -> None:
    config = dotenv_values(DIRECTORY.parent / "backend" / ".env")
    sent_prompts = []

    def record_prompt(request: httpx.Request) -> None:
        sent_prompts.append(json.loads(request.content)["input"]["prompt"])

    cases = []
    with httpx.Client(event_hooks={"request": [record_prompt]}) as transport:
        client = dashscope.Client(
            api_key=config["aliyun"], http_client=transport, max_retries=0, timeout=30
        )
        for keyword in KEYWORDS:
            runs = {}
            for name, prompt in (
                ("keyword_before", keyword),
                ("existing_long_prompt", existing_prompt(keyword)),
                ("keyword_after", keyword),
            ):
                response = client.apps.completions.create(
                    app_id=config["search_id_aliyun"], prompt=prompt
                )
                assert sent_prompts[-1] == prompt
                pages, metadata = extract_pages(response)
                runs[name] = {
                    "sent_prompt": sent_prompts[-1],
                    "metadata": metadata,
                    "pages": [{"title": page["title"], "url": page["url"]} for page in pages],
                }

            before, long_prompt, after = (
                [page["url"] for page in run["pages"]] for run in runs.values()
            )
            comparison = {
                "keyword": keyword,
                "keyword_repeat_same_order": before == after,
                "keyword_page_count": len(before),
                "long_prompt_page_count": len(long_prompt),
                "shared_urls": len(set(before) & set(long_prompt)),
            }
            print(json.dumps(comparison, ensure_ascii=True), flush=True)
            cases.append({"comparison": comparison, "runs": runs})

    output = DIRECTORY / "results.json"
    output.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
