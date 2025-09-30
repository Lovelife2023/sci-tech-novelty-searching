# # src/easyrag/pipeline/pipeline.py
#
# import asyncio
# from typing import Dict, Any, List
# import structlog
# from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline as hf_pipeline
# from pydantic import BaseModel, Field, ValidationError
# import pkg_resources
#
# from easyrag.custom.retrievers import SparseRetriever, DenseRetriever, FusionRetriever
# from easyrag.custom.rerankers import BgeReranker
# from easyrag.custom.context_compressor import ContextCompressor
#
#
# logger = structlog.get_logger(__name__)
#
# class PipelineConfig(BaseModel):
#     bm25_index_path: str
#     qdrant_url: str
#     collection_name: str
#     embedding: Dict[str, Any]
#     rerank: Dict[str, Any]
#     compressor: Dict[str, Any]
#     llm: Dict[str, Any]
#     retrieve_n: int = Field(..., alias="retrieve_n")
#     top_k: int
#
# class ReportFormatter:
#     TEMPLATE_INITIAL = """
# 你是资深的科技查新专家，请为项目评审组撰写一份完整、结构化的“科技查新报告”。报告必须严格基于提供的“检索结果概述”进行分析和判断，并逐一覆盖以下创新点。请严格按照下述格式输出：
#
# 【基本信息】
# - 编号：{report_number}
# - 课题：{topic}
# - 委托单位：{client}
# - 委托日期：{entrust_date}
# - 查新完成日期：{report_date}
#
# 【一、查新目的】
# {purpose}
#
# 【二、科学技术要点】
# {tech_points}
#
# 【三、创新点】
# {novelty_points}
#
# 【四、检索范围与方法】
# - 检索词：{expanded_query}
# - 检索数据库：国内外主要期刊、专利、标准、会议论文等
# - 检索策略：先用稀疏检索（BM25）拉取 top {top_k} 条候选，再用稠密检索（向量检索）重排序
#
# 【五、检索结果概述】
# 以下是与查新点相关的检索结果摘要：
# {context_str}
#
# 【六、创新点对比分析】
# 请根据“检索结果概述”中的信息，逐一分析每个创新点与现有技术或文献的异同。重点突出创新点在技术原理、实现方法、应用领域或性能指标上的新颖之处，或指出其与现有技术的相似性。如果检索结果中没有直接对应的对比信息，请说明。
#
# 【七、查新结论与建议】
# 请根据“检索结果概述”和“创新点对比分析”，对每个创新点分别给出明确的查新结论和建议。
# 对于每个创新点：
# - **创新点描述**：[请重复该创新点原文]
# - **是否新颖**：[新颖/不新颖/部分新颖/待定]
# - **理由**：[详细阐述判断新颖性或不新颖性的具体理由，必须基于“检索结果概述”中的证据。如果检索结果中存在相似内容，请引用或提及。如果检索结果未能充分证明其新颖性，请说明。]
# - **后续建议**：[针对该创新点，提出具体、可操作的后续研究、开发或查新建议。例如，建议进一步检索特定领域文献、优化技术方案、拓展应用场景或进行专利布局等。]
#
# 请使用小标题和编号清晰呈现，语言正式严谨。
# """
#     @staticmethod
#     def format_initial(**kwargs) -> str:
#         return ReportFormatter.TEMPLATE_INITIAL.format(**kwargs)
#
# class EasyRAGPipeline:
#     def __init__(self, config_dict: Dict[str, Any]):
#         # 1. 验证并加载配置
#         try:
#             self.cfg = PipelineConfig(**config_dict)
#         except ValidationError as e:
#             logger.error("Invalid pipeline config", error=e.json())
#             raise
#
#         # 2. 强制使用 CPU
#         device = self.cfg.embedding.get("device", "cpu")
#         if device != "cpu":
#             logger.warning("Forcing device to CPU", configured_device=device)
#         self.device = "cpu"
#
#         # 3. 初始化稀疏 & 稠密检索器
#         self.sr = SparseRetriever(bm25_index_path=self.cfg.bm25_index_path)
#         self.dr = DenseRetriever(
#             qdrant_url=self.cfg.qdrant_url,
#             collection_name=self.cfg.collection_name,
#             embedding_model_config=self.cfg.embedding,
#             device=self.device
#         )
#         self.fr = FusionRetriever(self.sr, self.dr)
#
#         # 4. 初始化重排器 & 压缩器
#         self.reranker = BgeReranker(
#             model_path=self.cfg.rerank["model_path"],
#             early_layers=self.cfg.rerank["early_layers"],
#             full_layers=self.cfg.rerank["full_layers"],
#             early_threshold=self.cfg.rerank["early_threshold"],
#             device=self.device
#         )
#         self.compressor = ContextCompressor(
#             compress_method=self.cfg.compressor["method"],
#             compressor_model_name_or_path=self.cfg.compressor["model_name_or_path"],
#             compressor_max_input_length=self.cfg.compressor["max_input_length"],
#             compressor_max_output_length=self.cfg.compressor["max_output_length"],
#             compressor_min_output_length=self.cfg.compressor["min_output_length"],
#             local_files_only=self.cfg.compressor["local_files_only"],
#             device=self.device
#         )
#
#         # 5. 打印检索后端信息
#         logger.info(
#             "Retriever backends in use",
#             bm25_index=self.cfg.bm25_index_path,
#             qdrant_url=self.cfg.qdrant_url,
#             qdrant_collection=self.cfg.collection_name
#         )
#
#         # 6. 打印关键 Python 包版本（可选子集）
#         versions = {dist.project_name: dist.version for dist in pkg_resources.working_set}
#         logger.info(
#             "📦 Python packages versions (subset)",
#             transformers=versions.get("transformers"),
#             qdrant_client=versions.get("qdrant-client"),
#             rank_bm25=versions.get("rank_bm25"),
#             jieba=versions.get("jieba_fast")
#         )
#
#         # 7. 打印加载的核心模型路径
#         logger.info(
#             "⚙️ Loaded modules",
#             embedding_model=self.cfg.embedding["name"],
#             compressor_method=self.cfg.compressor["method"],
#             reranker_model=self.cfg.rerank["model_path"],
#             llm_model=self.cfg.llm["model_path"]
#         )
#
#         # 8. 初始化本地 LLM
#         llm_cfg = self.cfg.llm
#         tokenizer = AutoTokenizer.from_pretrained(
#             llm_cfg["model_path"],
#             trust_remote_code=True,
#             local_files_only=llm_cfg.get("local_files_only", False)
#         )
#         model = AutoModelForCausalLM.from_pretrained(
#             llm_cfg["model_path"],
#             trust_remote_code=True,
#             local_files_only=llm_cfg.get("local_files_only", False)
#         ).to(self.device)
#
#         device_idx = -1  # CPU
#         self.pipe = hf_pipeline(
#             "text-generation",
#             model=model,
#             tokenizer=tokenizer,
#             max_new_tokens=llm_cfg.get("max_new_tokens", 2048),
#             do_sample=llm_cfg.get("do_sample", True),
#             top_p=llm_cfg.get("top_p", 0.95),
#             temperature=llm_cfg.get("temperature", 0.7),
#             device=device_idx
#         )
#
#         # self.retriever_bm25 = SparseRetriever(config["bm25_index_path"])
#         # self.retriever_bm25 = SparseRetriever(cfg["bm25_index_path"])
#         # 错误行已修复：将 cfg 改为 self.cfg
#         # self.retriever_bm25 = SparseRetriever(self.cfg.bm25_index_path)
#         self.retriever_bm25 = self.sr
#
#         # 9. 最终初始化完成日志
#         logger.info("EasyRAGPipeline initialized", config=self.cfg.dict())
#
#     async def _retrieve_async(self, query: str, top_n: int) -> List[Any]:
#         sparse_task = asyncio.to_thread(self.sr.retrieve, query, top_n)
#         dense_task = asyncio.to_thread(self.dr.retrieve, query, top_n)
#         await asyncio.gather(sparse_task, dense_task)
#         combined = self.fr.retrieve(query, top_n=top_n)
#         reranked = self.reranker.rerank(query, combined, top_k=self.cfg.top_k)
#         return reranked
#
#     async def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
#         query = payload["query"]
#         top_k = payload.get("top_k", self.cfg.top_k)
#         docs = await self._retrieve_async(query, self.cfg.retrieve_n)
#         if not docs:
#             logger.warning("Empty retrieval, fallback to query context", query=query)
#             contexts = [query] * top_k
#         else:
#             contexts = [doc.page_content for doc in docs[:top_k]]
#         ctx_str = await asyncio.to_thread(self.compressor.compress, contexts, query)
#         logger.info("Context compressed", length=len(ctx_str))
#         return {"contexts": contexts, "context_str": ctx_str}
#
#     def run_sync(self, payload: Dict[str, Any]) -> Dict[str, Any]:
#         return asyncio.run(self.run(payload))
#
#     async def _generate_async(self, prompt: str) -> str:
#         out = await asyncio.to_thread(self.pipe, prompt, return_full_text=False)
#         if isinstance(out, list):
#             return out[0].get("generated_text", "") if isinstance(out[0], dict) else str(out[0])
#         return str(out)
#
#     def generate_report(self, metadata: Dict[str, Any]) -> str:
#         prompt = ReportFormatter.format_initial(**metadata)
#         return asyncio.run(self._generate_async(prompt))
#
#     def generate(self, prompt: str) -> str:
#         return asyncio.run(self._generate_async(prompt))
#
#     # 在 EasyRAGPipeline 类中添加
#     # def run_bm25_only(self, query: str, top_k: int = 10) -> List[str]:
#     #     """
#     #     仅执行 BM25 稀疏检索，用于与 RAG 检索做效果对比。
#     #     """
#     #     # self.retriever_bm25.load_index()
#     #     docs = self.retriever_bm25.retrieve(query, top_k=top_k)
#     #     return [doc.page_content for doc in docs]
#
#     def run_bm25_only(self, query: str, top_k: int = 10) -> List[str]:
#         """
#         仅执行 BM25 稀疏检索，用于与 RAG 检索做效果对比。
#         """
#         # 关键修改：将top_k作为位置参数传递给retrieve方法
#         docs = self.retriever_bm25.retrieve(query, top_k)
#         return [doc.page_content for doc in docs]



import asyncio
from typing import Dict, Any, List
import structlog
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline as hf_pipeline
from pydantic import BaseModel, Field, ValidationError
import pkg_resources

from easyrag.custom.retrievers import SparseRetriever, DenseRetriever, FusionRetriever
from easyrag.custom.rerankers import BgeReranker
from easyrag.custom.context_compressor import ContextCompressor

logger = structlog.get_logger(__name__)

class PipelineConfig(BaseModel):
    bm25_index_path: str
    qdrant_url: str
    collection_name: str
    embedding: Dict[str, Any]
    rerank: Dict[str, Any]
    compressor: Dict[str, Any]
    llm: Dict[str, Any]
    retrieve_n: int = Field(..., alias="retrieve_n")
    top_k: int

class ReportFormatter:
    TEMPLATE_INITIAL = """
你是资深的科技查新专家，请为项目评审组撰写一份完整、结构化的“科技查新报告”。报告必须严格基于提供的“检索结果概述”进行分析和判断，并逐一覆盖以下创新点。请严格按照下述格式输出：

【基本信息】
- 编号：{report_number}
- 课题：{topic}
- 委托单位：{client}
- 委托日期：{entrust_date}
- 查新完成日期：{report_date}

【一、查新目的】
{purpose}

【二、科学技术要点】
{tech_points}

【三、创新点】
{novelty_points}

【四、检索范围与方法】
- 检索词：{expanded_query}
- 检索数据库：国内外主要期刊、专利、标准、会议论文等
- 检索策略：先用稀疏检索（BM25）拉取 top {top_k} 条候选，再用稠密检索（向量检索）重排序

【五、检索结果概述】
以下是与查新点相关的检索结果摘要：
{context_str}

【六、创新点对比分析】
请根据“检索结果概述”中的信息，逐一分析每个创新点与现有技术或文献的异同。重点突出创新点在技术原理、实现方法、应用领域或性能指标上的新颖之处，或指出其与现有技术的相似性。如果检索结果中没有直接对应的对比信息，请说明。

【七、查新结论与建议】
请根据“检索结果概述”和“创新点对比分析”，对每个创新点分别给出明确的查新结论和建议。
对于每个创新点：
- **创新点描述**：[请重复该创新点原文]
- **是否新颖**：[新颖/不新颖/部分新颖/待定]
- **理由**：[详细阐述判断新颖性或不新颖性的具体理由，必须基于“检索结果概述”中的证据。如果检索结果中存在相似内容，请引用或提及。如果检索结果未能充分证明其新颖性，请说明。]
- **后续建议**：[针对该创新点，提出具体、可操作的后续研究、开发或查新建议。例如，建议进一步检索特定领域文献、优化技术方案、拓展应用场景或进行专利布局等。]

请使用小标题和编号清晰呈现，语言正式严谨。
"""
    @staticmethod
    def format_initial(**kwargs) -> str:
        return ReportFormatter.TEMPLATE_INITIAL.format(**kwargs)

class EasyRAGPipeline:
    def __init__(self, config_dict: Dict[str, Any]):
        try:
            self.cfg = PipelineConfig(**config_dict)
        except ValidationError as e:
            logger.error("Invalid pipeline config", error=e.json())
            raise

        device = self.cfg.embedding.get("device", "cpu")
        if device != "cpu":
            logger.warning("Forcing device to CPU", configured_device=device)
        self.device = "cpu"

        self.sr = SparseRetriever(bm25_index_path=self.cfg.bm25_index_path)
        self.dr = DenseRetriever(
            qdrant_url=self.cfg.qdrant_url,
            collection_name=self.cfg.collection_name,
            embedding_model_config=self.cfg.embedding,
            device=self.device
        )
        self.fr = FusionRetriever(self.sr, self.dr)

        self.reranker = BgeReranker(
            model_path=self.cfg.rerank["model_path"],
            early_layers=self.cfg.rerank["early_layers"],
            full_layers=self.cfg.rerank["full_layers"],
            early_threshold=self.cfg.rerank["early_threshold"],
            device=self.device
        )
        self.compressor = ContextCompressor(
            compress_method=self.cfg.compressor["method"],
            compressor_model_name_or_path=self.cfg.compressor["model_name_or_path"],
            compressor_max_input_length=self.cfg.compressor["max_input_length"],
            compressor_max_output_length=self.cfg.compressor["max_output_length"],
            compressor_min_output_length=self.cfg.compressor["min_output_length"],
            local_files_only=self.cfg.compressor["local_files_only"],
            device=self.device
        )

        logger.info("Retriever backends in use",
                    bm25_index=self.cfg.bm25_index_path,
                    qdrant_url=self.cfg.qdrant_url,
                    qdrant_collection=self.cfg.collection_name)

        versions = {dist.project_name: dist.version for dist in pkg_resources.working_set}
        logger.info("\U0001f4e6 Python packages versions (subset)",
                    transformers=versions.get("transformers"),
                    qdrant_client=versions.get("qdrant-client"),
                    rank_bm25=versions.get("rank_bm25"),
                    jieba=versions.get("jieba_fast"))

        logger.info("\u2699\ufe0f Loaded modules",
                    embedding_model=self.cfg.embedding["name"],
                    compressor_method=self.cfg.compressor["method"],
                    reranker_model=self.cfg.rerank["model_path"],
                    llm_model=self.cfg.llm["model_path"])

        llm_cfg = self.cfg.llm
        tokenizer = AutoTokenizer.from_pretrained(
            llm_cfg["model_path"],
            trust_remote_code=True,
            local_files_only=llm_cfg.get("local_files_only", False)
        )
        model = AutoModelForCausalLM.from_pretrained(
            llm_cfg["model_path"],
            trust_remote_code=True,
            local_files_only=llm_cfg.get("local_files_only", False)
        ).to(self.device)

        device_idx = -1
        self.pipe = hf_pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=llm_cfg.get("max_new_tokens", 2048),
            do_sample=llm_cfg.get("do_sample", True),
            top_p=llm_cfg.get("top_p", 0.95),
            temperature=llm_cfg.get("temperature", 0.7),
            device=device_idx
        )

        self.retriever_bm25 = self.sr

        logger.info("EasyRAGPipeline initialized", config=self.cfg.dict())

    async def _retrieve_async(self, query: str, top_n: int) -> List[Any]:
        sparse_task = asyncio.to_thread(self.sr.retrieve, query, top_n)
        dense_task = asyncio.to_thread(self.dr.retrieve, query, top_n)
        await asyncio.gather(sparse_task, dense_task)
        combined = self.fr.retrieve(query, top_n=top_n)
        reranked = self.reranker.rerank(query, combined, top_k=self.cfg.top_k)
        return reranked

    async def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        query = payload["query"]
        top_k = payload.get("top_k", self.cfg.top_k)
        docs = await self._retrieve_async(query, self.cfg.retrieve_n)
        if not docs:
            logger.warning("Empty retrieval, fallback to query context", query=query)
            contexts = [query] * top_k
        else:
            contexts = [doc.page_content for doc in docs[:top_k]]

        # 主压缩方式
        ctx_str = await asyncio.to_thread(self.compressor.compress, contexts, query)

        # 如主压缩过短，则回退到 BM25
        if len(ctx_str) < 300:
            logger.warning("Compressed context too short, fallback to BM25", length=len(ctx_str))
            fallback_compressor = ContextCompressor(
                compress_method="bm25_extract",
                compress_rate=self.cfg.compressor.get("compress_rate", 0.5)
            )
            ctx_str = await asyncio.to_thread(fallback_compressor.compress, contexts, query)

        logger.info("Context compressed", length=len(ctx_str))
        return {"contexts": contexts, "context_str": ctx_str}

    def run_sync(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return asyncio.run(self.run(payload))

    async def _generate_async(self, prompt: str) -> str:
        out = await asyncio.to_thread(self.pipe, prompt, return_full_text=False)
        if isinstance(out, list):
            return out[0].get("generated_text", "") if isinstance(out[0], dict) else str(out[0])
        return str(out)

    def generate_report(self, metadata: Dict[str, Any]) -> str:
        prompt = ReportFormatter.format_initial(**metadata)
        return asyncio.run(self._generate_async(prompt))

    def generate(self, prompt: str) -> str:
        return asyncio.run(self._generate_async(prompt))

    def run_bm25_only(self, query: str, top_k: int = 10) -> List[str]:
        docs = self.retriever_bm25.retrieve(query, top_k)
        return [doc.page_content for doc in docs]
