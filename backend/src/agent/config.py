# from base_llm import dp

# print(dp.invoke("你尝试去网络上搜索一下今天多少号").content)



# import os
# import dashscope
# from dashscope import DashScopeError
# from dotenv import load_dotenv

# load_dotenv()

# client = dashscope.Client(
#     api_key=os.getenv("aliyun"))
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