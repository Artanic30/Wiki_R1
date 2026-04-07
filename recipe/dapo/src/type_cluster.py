from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity

def text_sim_dict(url2text):
    urls = list(url2text.keys())
    intros = [url2text[u] for u in urls]

    # 1. TF-IDF 向量化
    vectorizer = TfidfVectorizer(stop_words="english")  # 可根据需要加 tokenizer
    tfidf_matrix = vectorizer.fit_transform(intros)

    # 2. 两两余弦相似度
    similarity_matrix = cosine_similarity(tfidf_matrix)

    # 3. 映射回 dict（可选）
    pair2sim = {}
    for i, url_i in enumerate(urls):
        for j, url_j in enumerate(urls):
            if url_i not in pair2sim:
                pair2sim[url_i] = {}
            pair2sim[url_i][url_j] = similarity_matrix[i, j]

    return pair2sim

def cluster_words(word_list, n_clusters=3, random_state=42):
    """
    对词表进行聚类

    参数:
    word_list (list): 要聚类的词语列表
    n_clusters (int): 聚类数量，默认为3
    random_state (int): 随机种子，默认为42

    返回:
    tuple: (word_to_cluster_dict, cluster_to_words_dict)
        word_to_cluster_dict: 每个词对应cluster的字典
        cluster_to_words_dict: 每个cluster包含的词的字典
    """
    # 使用TF-IDF将词语转换为向量
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(1, 3))
    X = vectorizer.fit_transform(word_list)

    # 使用K-Means进行聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    kmeans.fit(X)

    # 创建word到cluster的映射字典
    word_to_cluster = {word: cluster.item() for word, cluster in zip(word_list, kmeans.labels_)}

    # 创建cluster到words的映射字典
    cluster_to_words = defaultdict(list)
    for word, cluster in zip(word_list, kmeans.labels_):
        cluster_to_words[cluster.item()].append(word)

    # 将defaultdict转换为普通dict
    cluster_to_words = dict(cluster_to_words)

    return word_to_cluster, cluster_to_words


def cluster_types(input_dict, n_clusters=3):
    # 提取类型和对应的字符串描述
    types = list(input_dict.keys())
    descriptions = list(input_dict.values())

    # 文本向量化（TF-IDF）
    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(descriptions)

    # 聚类（K-means）
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(X)

    # 生成结果字典
    type_to_cluster = {}
    cluster_to_types = defaultdict(list)

    for type_name, cluster_id in zip(types, clusters):
        type_to_cluster[type_name] = cluster_id.item()
        cluster_to_types[cluster_id.item()].append(type_name)

    return type_to_cluster, dict(cluster_to_types)


def cluster_acc(acc_dict, num_clusters):
    # 创建聚类边界
    cluster_bounds = [i / num_clusters for i in range(num_clusters + 1)]

    # 初始化映射字典
    data_to_cluster = {}
    cluster_to_data = {f"cluster_{i}": [] for i in range(num_clusters)}

    # 分配每个data_id到对应的聚类
    for data_id, accuracy in acc_dict.items():
        # 处理边界情况：accuracy = 1.0
        if accuracy == 1.0:
            cluster_idx = num_clusters - 1
        else:
            cluster_idx = int(accuracy * num_clusters)

        cluster_name = f"cluster_{cluster_idx}"
        data_to_cluster[data_id] = cluster_name
        cluster_to_data[cluster_name].append(data_id)

    return data_to_cluster, cluster_to_data


# 示例用法
if __name__ == "__main__":
    words = ["苹果", "香蕉", "橙子", "汽车", "公交车", "自行车", "狗", "猫", "鸟"]
    word_cluster, cluster_words = cluster_words(words, n_clusters=3)

    print("每个词对应的cluster:")
    print(word_cluster)

    print("\n每个cluster包含的词:")
    print(cluster_words)