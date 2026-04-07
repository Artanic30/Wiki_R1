import os
import json
import argparse
import hashlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

def text_sim_dict(url2text, topk=50, block_size=5000):
    urls = list(url2text.keys())
    texts = [url2text[u] for u in urls]

    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(texts)  # CSR
    N = X.shape[0]

    K = {u: {} for u in urls}

    for start in tqdm(range(0, N, block_size)):
        end = min(start + block_size, N)
        sims_block = cosine_similarity(X[start:end], X, dense_output=False)  # CSR (bs, N)

        for bi in range(sims_block.shape[0]):
            gi = start + bi
            row = sims_block.getrow(bi)
            idx = row.indices
            val = row.data

            # 去掉自身，稍后单独设为 1.0
            self_mask = idx != gi
            idx = idx[self_mask]
            val = val[self_mask]

            if idx.size > 0:
                if idx.size > topk:
                    topk_idx = np.argpartition(val, -topk)[-topk:]
                    idx = idx[topk_idx]
                    val = val[topk_idx]
                order = np.argsort(-val)
                idx = idx[order]
                val = val[order]

            ui = urls[gi]
            # 写入 topk
            for j, s in zip(idx, val):
                uj = urls[j]
                K[ui][uj] = float(s)

    # 保证自相似存在
    for u in urls:
        K[u][u] = 1.0

    return K

def truncate_words(text, k):
    words = text.split()
    truncated = ' '.join(words[:k])
    if len(words) > k:
        truncated += " ..."
    return truncated


def build_url2intro_from_kb(kb_data, intro_max_words=80):
    """
    将 KB 数据构造成 {url: intro_text} 映射。
    支持两种结构：
      - list[dict], 每个元素包含 'url' 与 'section_texts' 或 'KB_text'
      - dict[url] = item, 其中 item 包含 'section_texts' 或 'KB_text'
    """
    url2intro = {}

    # 标准化为 dict[url] -> item
    if isinstance(kb_data, list):
        tmp = {}
        for it in kb_data:
            url = it.get('url')
            if not url:
                continue
            tmp[url] = it
        kb_dict = tmp
    elif isinstance(kb_data, dict):
        kb_dict = kb_data
    else:
        raise ValueError("Unsupported kb_data format. Expect list or dict.")

    for url, item in kb_dict.items():
        if not isinstance(item, dict):
            continue

        if 'section_texts' in item and item['section_texts']:
            intro_part = item['section_texts'][0]
        else:
            kb_text = item.get('KB_text')
            if isinstance(kb_text, list) and kb_text:
                intro_part = kb_text[0]
            elif isinstance(kb_text, str):
                intro_part = kb_text
            else:
                intro_part = ""

        if not isinstance(intro_part, str):
            intro_part = str(intro_part)

        url2intro[url] = truncate_words(intro_part, intro_max_words)

    return url2intro


def compute_k_from_url2intro(url2intro, cache_dir=None):
    """
    基于 {url: intro} 计算相似度矩阵 K，并使用内容哈希做缓存。
    返回:
      - K: dict[url_i][url_j] = similarity
      - cache_file: 实际使用/写入的缓存路径（可能不存在）
    """
    if cache_dir is None:
        cache_dir = os.path.join(os.getcwd(), 'cache_KB_sim')
    os.makedirs(cache_dir, exist_ok=True)

    url2intro_str = json.dumps(url2intro, sort_keys=True, ensure_ascii=False)
    cache_hash = hashlib.md5(url2intro_str.encode('utf-8')).hexdigest()
    cache_file = os.path.join(cache_dir, f'KB_sim_{cache_hash}.json')

    K = text_sim_dict(url2intro)
    with open(cache_file, 'w') as f:
        f.write(json.dumps(K, indent=2, ensure_ascii=False))
    return K, cache_file


def main():
    parser = argparse.ArgumentParser()
    # 输入地址可以空着：当为空字符串时，不进行加载与写出，只演示流程
    parser.add_argument('--kb_json', type=str, default='/public/home/qiult/projects/RL_KIVQA_verl_qlt/verl/data/kivqa_data/annotation/final_related_KB_reflectiVA_v2.json', help='KB 文件路径（可留空）')
    parser.add_argument('--out_dir', type=str, default='/public/home/qiult/projects/RL_KIVQA_verl_qlt/verl/cache_KB_sim/final_data_v2_kb_sim.json', help='输出目录（可留空）')
    parser.add_argument('--intro_max_words', type=int, default=80)
    args = parser.parse_args()

    if not args.kb_json:
        print("kb_json 为空：跳过文件加载。可直接调用 compute_k_from_url2intro(url2intro) 复用功能。")
        return

    with open(args.kb_json, 'r') as f:
        kb_data = json.load(f)

    # kb_data = kb_data[:10]

    url2intro = build_url2intro_from_kb(kb_data, intro_max_words=args.intro_max_words)
    K, cache_file = compute_k_from_url2intro(url2intro)
    print(f'cache used: {cache_file}')
    print(f'K size: {len(K)}')

    if args.out_dir:
        os.makedirs(os.path.dirname(args.out_dir), exist_ok=True)
        initial_path = os.path.join(args.out_dir)
        with open(initial_path, 'w') as f:
            json.dump(K, f)
        print(f'K saved to {initial_path}')
    else:
        print("out_dir 为空：不写出 initial.json")


if __name__ == '__main__':
    main()