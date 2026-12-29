from pydantic import BaseModel,Field
from operator import add
from typing import TypedDict,Annotated
from langchain.messages import AnyMessage
from langgraph.graph.message import add_messages



class AllState(BaseModel):
    message :Annotated[list[AnyMessage],add_messages]
    # research_topic :str
    #并行
    keyword_all :Annotated[list,add] = None #搜索过的关键字
    reason_all :Annotated[list[str],add] = None #所有关键字的搜索原因
    summary: Annotated[list[str], add] = Field(default_factory=list)
    summary_url: Annotated[list[str], add] = Field(default_factory=list)
    #并行
    reason :list[str] = None #当前需要搜索的关键字的搜索原因
    keyword : list[str] = None #当前需要搜索的关键字
    
    keyword_top_line :int = 6 #每轮的关键字生成上限
    reflection_top_line :int = 3 #反思轮数上限
    now_reflection_num :int = 1 #当前反思轮数
    
class QuaryState(BaseModel):
    search_quary: list[str]
    search_reason : list[str]
    
    
