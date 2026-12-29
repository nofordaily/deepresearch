"""
四个节点：关键字生成->搜索获取摘要->反思是否完善，不完善则生成补搜关键字，跳回上一个补搜，完善则到下一个节点->生成规范报告
"""
from base_llm import keyword_generate_agent, reflection_agent, search_summary_agent,report_agent    
import os
from langchain_core.messages import HumanMessage,AIMessage
from langgraph.graph import START,END,StateGraph
from langgraph.types import Command,Send
from state import AllState,QuaryState

builder = StateGraph(AllState)

def intents(State:AllState):
    """意图识别节点，根据humanmessage更新state的research_topic字段"""
    pass

def keyword_generate(State:AllState):
    """关键字生成"""
    quary = State.message[0].content
    keyword_top_line = State.keyword_top_line
    keyword = keyword_generate_agent(quary,keyword_top_line)
    return {"keyword" : keyword[0],"reason" : keyword[1]}

def send_to_search(State: AllState) -> list[Send]:
    """为每个关键词派发原因和已知来源，搜索由目标节点执行。"""
    return [
        Send("search", {"keyword": keyword, "reason": reason,})
        for keyword, reason in zip(State.keyword, State.reason, strict=True)
    ]

#mcp考虑加上速率限制，防止429，li
def search(task: dict[str, str]) -> dict[str, list[str]]:
    """搜索单个关键词，并将本次搜索的四项数据一起追加到状态。"""
    keyword = task["keyword"]
    summary, url = search_summary_agent(keyword)
    return {
        "keyword_all": [keyword],
        "reason_all": [task["reason"]],
        "summary": summary,
        "summary_url": url,
    }


def reflection_search(State: AllState):
    """判断资料覆盖度，并准备下一轮尚未搜索的关键词。"""
    if State.now_reflection_num > State.reflection_top_line or State.keyword_top_line <= 0:
        return {"keyword": [], "reason": []}
    research_topic = State.message[0].content
    keyword,reason = reflection_agent(research_topic,State.summary,State.keyword_top_line)
    return {"keyword" : keyword,"reason":reason,"now_reflection_num" : State.now_reflection_num+1}

def reflection_router(State: AllState):
    return send_to_search(State) if State.keyword else "report_generate"

def report_generate(State:AllState):
    quary = State.message[0].content
    summaries = [
        f"{text}\n来源：{url}"
        for text, url in zip(State.summary, State.summary_url, strict=True)
    ]
    return {"message": report_agent(quary, summaries)}



builder.add_node("keyword_generate",keyword_generate)
builder.add_node("search",search)
builder.add_node("reflection_search",reflection_search)
builder.add_node("report_generate",report_generate)

#start：message、keyword_top_line、reflection_top_line
builder.add_edge(START,"keyword_generate")
builder.add_conditional_edges("keyword_generate",send_to_search,["search"])
builder.add_edge("search","reflection_search")
builder.add_conditional_edges("reflection_search",reflection_router,["search","report_generate"])

graph = builder.compile(name="deepresearch")

if __name__ == "__main__":
    if not os.getenv("search_id_aliyun"):
        raise SystemExit("请先在 backend/.env 中填写百炼工作流应用 ID：search_id_aliyun")
    result = graph.invoke({
        "message": [HumanMessage(content="帮我分析一下现在宜宾的就业形势")],
        "keyword_top_line": 3,
        "reflection_top_line": 3,
    })
    print(result["message"][-1].content)
