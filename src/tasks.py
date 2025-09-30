import os
import traceback
from datetime import datetime
from src.celery_app import celery
from easyrag.custom.novelty_request_parser import parse_novelty_request
from easyrag.custom.textrank_keyword_extractor import extract_keywords_textrank
from easyrag.configs.load_config import load_config
from easyrag.pipeline.pipeline import EasyRAGPipeline
from easyrag.custom.template import PROMPT_INITIAL, PROMPT_INTEGRATION
from easyrag.custom.context_compressor import ContextCompressor
import structlog
from structlog.contextvars import bind_contextvars

logger = structlog.get_logger(__name__)

_pipe = None
_cfg = None


def get_pipeline():
    global _pipe, _cfg
    if _pipe is None:
        _cfg = load_config("src/configs/easyrag.yaml")
        _pipe = EasyRAGPipeline(_cfg)
    return _pipe, _cfg


@celery.task(bind=True)
def generate_report_task(self, upload_path: str, top_k: int, context: dict = None):
    if context:
        bind_contextvars(**context)

    try:
        pipe, cfg = get_pipeline()
        report_no = cfg.get("report_number") or datetime.now().strftime("%Y%m%d%H%M%S")
        logger.info("Start task", upload_path=upload_path, top_k=top_k, report_no=report_no)

        # 1. 解析委托单
        self.update_state(state="RUNNING", meta={"step": "parsing"})
        data = parse_novelty_request(upload_path)

        # 2. 截断文本
        self.update_state(state="RUNNING", meta={"step": "truncating"})
        data["tech_points"] = data.get("tech_points", "")[:300]
        data["novelty_points"] = data.get("novelty_points", "")[:300]

        # 3. 关键词提取
        self.update_state(state="RUNNING", meta={"step": "expanding_keywords"})
        kw1 = extract_keywords_textrank(data["tech_points"])
        kw2 = extract_keywords_textrank(data["novelty_points"])
        data["expanded_query"] = f"{data['topic']}；{kw1}；{kw2}"
        logger.info("🧪 [DEBUG] 使用 TextRank 自动提取关键词", expanded_query=data["expanded_query"])

        # 4. 检索与压缩
        self.update_state(state="RUNNING", meta={"step": "retrieving"})
        retrieval = pipe.run_sync({"query": data["expanded_query"], "top_k": top_k})
        contexts = retrieval["contexts"]
        context_str = "\n".join(contexts)

        logger.info("🧪 [DEBUG] 压缩前 contexts[:3]", contexts_preview=contexts[:3])
        logger.info("🧪 [DEBUG] 拼接后的 context_str[:300]", context_snippet=context_str[:300])

        original_length = sum(len(c) for c in contexts)
        compressed_length = len(context_str)
        compression_ratio = round(compressed_length / original_length, 4) if original_length else 0.0

        logger.info("🧪 [DEBUG] 主用上下文压缩率", method=cfg["compressor"]["method"],
                    original_len=original_length,
                    compressed_len=compressed_length,
                    ratio=compression_ratio)

        # 5. 保存主用压缩样例
        out_dir = cfg["output_dir"]
        os.makedirs(out_dir, exist_ok=True)
        main_sample_path = os.path.join(out_dir, f"context_sample_{cfg['compressor']['method']}_{report_no}.txt")
        with open(main_sample_path, "w", encoding="utf-8") as f:
            f.write(context_str[:1000])
        logger.info("🧪 [DEBUG] 主用压缩样例保存成功", path=main_sample_path)

        # 6. 保存备用压缩方法样例（bm25_extract or abstractive）
        alt_method = "abstractive" if cfg["compressor"]["method"] == "bm25_extract" else "bm25_extract"
        alt_compressor = ContextCompressor(
            compress_method=alt_method,
            compressor_model_name_or_path=cfg["compressor"].get("model_name_or_path", None),
            compressor_max_input_length=cfg["compressor"].get("max_input_length", 1024),
            compressor_max_output_length=cfg["compressor"].get("max_output_length", 50),
            compressor_min_output_length=cfg["compressor"].get("min_output_length", 10),
            local_files_only=cfg["compressor"].get("local_files_only", True),
            device="cpu"
        )
        alt_context_str = alt_compressor.compress(contexts, data["expanded_query"])
        alt_compressed_len = len(alt_context_str)
        alt_ratio = round(alt_compressed_len / original_length, 4) if original_length else 0.0
        logger.info("🧪 [DEBUG] 备用上下文压缩率", method=alt_method,
                    original_len=original_length,
                    compressed_len=alt_compressed_len,
                    ratio=alt_ratio)
        alt_path = os.path.join(out_dir, f"context_sample_{alt_method}_{report_no}.txt")
        with open(alt_path, "w", encoding="utf-8") as f:
            f.write(alt_context_str[:1000])
        logger.info("🧪 [DEBUG] 备用压缩样例保存成功", path=alt_path)

        # 7. 生成初稿
        self.update_state(state="RUNNING", meta={"step": "prompting_initial_draft"})
        entrust_dt = data.get("entrust_date", "")
        report_dt = datetime.now().strftime("%Y年%m月%d日")
        prompt1 = PROMPT_INITIAL.format(
            report_number=report_no,
            topic=data.get("topic", ""),
            client=data.get("client", ""),
            entrust_date=entrust_dt,
            report_date=report_dt,
            purpose=data.get("purpose", ""),
            tech_points=data["tech_points"],
            novelty_points=data["novelty_points"],
            expanded_query=data["expanded_query"],
            top_k=top_k,
            context_str=context_str,
            innovation_analysis=""
        )
        logger.info("🧪 [DEBUG] 实际调用的Prompt", prompt=prompt1)
        draft = pipe.generate(prompt1)

        # 8. 生成终稿
        self.update_state(state="RUNNING", meta={"step": "prompting_final_draft"})
        prompt2 = PROMPT_INTEGRATION.format(
            initial_report=draft,
            context_str=context_str
        )
        final = pipe.generate(prompt2)
        logger.info("🧪 [DEBUG] 最终 Prompt2", prompt=prompt2)

        # 9. 写出报告
        self.update_state(state="RUNNING", meta={"step": "writing_report"})
        out_path_draft = os.path.join(out_dir, f"report_{report_no}_draft.txt")
        out_path_final = os.path.join(out_dir, f"report_{report_no}_final.txt")
        with open(out_path_draft, "w", encoding="utf-8") as f:
            f.write(draft)
        with open(out_path_final, "w", encoding="utf-8") as f:
            f.write(final)

        logger.info("📄 报告已保存", draft_path=out_path_draft, final_path=out_path_final)
        return {"status": "SUCCESS", "report_path": out_path_final}

    except Exception as e:
        tb = traceback.format_exc()
        logger.error("Task failed", error=str(e), traceback=tb)
        return {"status": "FAIL", "error": str(e)}
