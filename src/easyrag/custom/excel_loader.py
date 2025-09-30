import pandas as pd
from typing import List
from langchain_core.documents import Document


def load_documents_from_excel(excel_path: str) -> List[Document]:
    """
    从 Excel 文件加载文献数据，转换为 LangChain Document 对象。
    """
    df = pd.read_excel(excel_path)

    # 指定你关心的字段
    title_col = "中文题名"
    author_col = "文献作者"
    year_col = "出版年"
    abstract_col = "中文摘要"

    # 检查字段是否存在
    for col in [title_col, author_col, year_col, abstract_col]:
        if col not in df.columns:
            raise ValueError(f"缺少字段：{col}")

    documents = []
    for _, row in df.iterrows():
        content = f"""标题：{row[title_col]}
作者：{row[author_col]}
年份：{row[year_col]}
摘要：{row[abstract_col]}
"""
        metadata = {
            "title": row[title_col],
            "author": row[author_col],
            "year": row[year_col]
        }
        documents.append(Document(page_content=content, metadata=metadata))

    return documents
