"""
召回率评测脚本
加载测试 queries → 分别跑纯向量检索和混合检索 → 计算 recall@5 → 输出对比报告
"""
import json
import time
import logging
from typing import List, Dict, Set
from pathlib import Path

# 添加项目根目录到 sys.path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import settings
from core.vector_store import VectorStoreManager

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_test_queries(file_path: str) -> List[Dict]:
    """加载测试查询数据"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def calculate_recall_at_k(retrieved_ids: List[str], relevant_ids: List[int], k: int) -> float:
    """计算 recall@k"""
    retrieved_set = set(retrieved_ids[:k])
    relevant_set = set(str(rid) for rid in relevant_ids)
    
    if not relevant_set:
        return 1.0  # 没有相关文档时，视为完美召回
    
    intersection = retrieved_set & relevant_set
    return len(intersection) / len(relevant_set)


def extract_doc_id_from_metadata(metadata: dict) -> str:
    """从元数据中提取文档 ID"""
    return str(metadata.get('document_id', ''))


def run_evaluation():
    """运行评测"""
    # 加载测试数据
    test_file = Path(__file__).parent / "test_queries.json"
    test_queries = load_test_queries(str(test_file))
    
    logger.info(f"Loaded {len(test_queries)} test queries")
    
    # 初始化向量存储管理器
    vs = VectorStoreManager()
    
    # 结果存储
    vector_recalls = []
    hybrid_recalls = []
    
    logger.info("Starting evaluation...")
    logger.info("=" * 80)
    
    for i, query_data in enumerate(test_queries):
        query = query_data['query']
        relevant_ids = query_data['relevant_doc_ids']
        
        logger.info(f"Query {i+1}/{len(test_queries)}: {query}")
        logger.info(f"  Relevant doc IDs: {relevant_ids}")
        
        # 1. 纯向量检索
        start_time = time.time()
        vector_results = vs.similarity_search(query, top_k=5)
        vector_time = time.time() - start_time
        
        vector_doc_ids = [extract_doc_id_from_metadata(doc.metadata) for doc in vector_results]
        vector_recall = calculate_recall_at_k(vector_doc_ids, relevant_ids, k=5)
        vector_recalls.append(vector_recall)
        
        logger.info(f"  Vector search: recall@5={vector_recall:.4f}, time={vector_time:.3f}s")
        logger.info(f"    Retrieved IDs: {vector_doc_ids}")
        
        # 2. 混合检索
        start_time = time.time()
        hybrid_results = vs.hybrid_search(query, top_k=5)
        hybrid_time = time.time() - start_time
        
        hybrid_doc_ids = [extract_doc_id_from_metadata(doc.metadata) for doc in hybrid_results]
        hybrid_recall = calculate_recall_at_k(hybrid_doc_ids, relevant_ids, k=5)
        hybrid_recalls.append(hybrid_recall)
        
        logger.info(f"  Hybrid search: recall@5={hybrid_recall:.4f}, time={hybrid_time:.3f}s")
        logger.info(f"    Retrieved IDs: {hybrid_doc_ids}")
        logger.info("-" * 40)
    
    # 计算平均召回率
    avg_vector_recall = sum(vector_recalls) / len(vector_recalls) if vector_recalls else 0
    avg_hybrid_recall = sum(hybrid_recalls) / len(hybrid_recalls) if hybrid_recalls else 0
    
    # 计算提升比例
    improvement = (avg_hybrid_recall - avg_vector_recall) / avg_vector_recall * 100 if avg_vector_recall > 0 else 0
    
    # 输出报告
    logger.info("=" * 80)
    logger.info("EVALUATION REPORT")
    logger.info("=" * 80)
    logger.info(f"Total queries: {len(test_queries)}")
    logger.info(f"Average Vector Recall@5: {avg_vector_recall:.4f} ({avg_vector_recall*100:.2f}%)")
    logger.info(f"Average Hybrid Recall@5: {avg_hybrid_recall:.4f} ({avg_hybrid_recall*100:.2f}%)")
    logger.info(f"Improvement: {improvement:+.2f}%")
    logger.info("=" * 80)
    
    # 保存结果到 JSON
    report = {
        "total_queries": len(test_queries),
        "avg_vector_recall@5": round(avg_vector_recall, 4),
        "avg_hybrid_recall@5": round(avg_hybrid_recall, 4),
        "improvement_percent": round(improvement, 2),
        "details": [
            {
                "query": test_queries[i]['query'],
                "vector_recall@5": round(vector_recalls[i], 4),
                "hybrid_recall@5": round(hybrid_recalls[i], 4),
            }
            for i in range(len(test_queries))
        ]
    }
    
    report_file = Path(__file__).parent / "recall_eval_report.json"
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Report saved to {report_file}")
    
    return avg_vector_recall, avg_hybrid_recall


if __name__ == "__main__":
    run_evaluation()
