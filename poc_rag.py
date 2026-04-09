import time
import numpy as np
import requests
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types
from dotenv import load_dotenv
import os

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


# ダミーデータ
tasks = [
    "タスク: 面接の準備。ステータス: 完了。日付: 2025-10-11",
    "タスク: ネットワーク概論の復習。ステータス: 進行中。日付: 2025-10-19",
    "タスク: bambooshootプロジェクトのAPI実装。ステータス: 未完了。日付: 未定",
    "タスク: スーパーへの買い物。ステータス: 完了。日付: 2025-10-20"
]
query = "最近のIT関連の学習やプロジェクトの進捗をまとめてフィードバックして欲ほしい"

# コサイン類似度を計算する関数
def get_top_k_context(query_emb, task_embs, tasks_list, k=2):
    similarities = np.dot(task_embs, query_emb.T).flatten()
    top_indices = np.argsort(similarities)[::-1][:k]
    return "\n".join([tasks_list[i] for i in top_indices])


print("~~~~~~~~~~~~~検証開始~~~~~~~~~~~~~~\n")


# 検証１つ目：ローカルベクトル化 × Gemini生成
def run_hybrid():
    print("\n検証１つ目：ローカルベクトル化 × Gemini生成 \n")

    # ベクトル化
    start_embed = time.time()
    embedder = SentenceTransformer('intfloat/multilingual-e5-small')
    task_embs = embedder.encode(tasks)
    query_emb = embedder.encode([query])

    context = get_top_k_context(query_emb, task_embs, tasks)
    end_embed = time.time()
    time_embed = end_embed - start_embed
    # print(f"[抽出されたコンテキスト]\n{context}")
    print("ベクトル化完了\n\n")


    # 文章生成
    start_gen = time.time()
    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"以下のデータをもとに返答して。\nデータ:\n{context}\n\n質問: {query}"

    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )
    end_gen = time.time()
    time_gen = end_gen - start_gen

    print(f"\nAIの回答：{response.text.strip()}")
    print(f"ベクトル化にかかった時間: {time_embed:.3f} 秒 | 生成時間: {time_gen:.3f} 秒")


# 検証2つ目：Geminiでベクトル化 × Gemini生成
def run_full_api():
    print("\n検証2つ目：Geminiでベクトル化 × Gemini生成\n")

    # ベクトル化
    start_embed = time.time()
    client = genai.Client(api_key=GEMINI_API_KEY)

    task_res = client.models.embed_content(model="gemini-embedding-001", contents=tasks)
    query_res = client.models.embed_content(model="gemini-embedding-001", contents=query)

    task_embs = np.array([emb.values for emb in task_res.embeddings])
    query_emb = np.array([query_res.embeddings[0].values])

    context = get_top_k_context(query_emb, task_embs, tasks)
    end_embed = time.time()
    time_embed = end_embed - start_embed
    # print(f"抽出されたコンテキスト：{context}")
    print("ベクトル化完了\n\n")

    # 文章生成
    start_gen = time.time()
    prompt = f"以下のデータをもとに返答して。\nデータ:\n{context}\n\n質問: {query}"

    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )
    end_gen = time.time()
    time_gen = end_gen - start_gen

    print(f"\nAIの回答：{response.text.strip()}")
    print(f"ベクトル化にかかった時間: {time_embed:.3f} 秒 | 生成時間: {time_gen:.3f} 秒")


# 検証3つ目：ローカルベクトル化 × Ollama生成
def run_full_local():
    print("\n検証3つ目：ローカルベクトル化 × Ollama生成")

    # ベクトル化 (パターン1と同じモデル)
    start_embed = time.time()
    embedder = SentenceTransformer('intfloat/multilingual-e5-small')
    task_embs = embedder.encode(tasks)
    query_emb = embedder.encode([query])

    context = get_top_k_context(query_emb, task_embs, tasks)
    end_embed = time.time()
    time_embed = end_embed - start_embed
    print(f"[抽出されたコンテキスト]\n{context}")
    print("ベクトル化完了\n\n")

    # 文章生成フェーズ (Ollama API）
    start_gen = time.time()
    prompt = f"以下のデータをもとに返答して。\nデータ:\n{context}\n\n質問: {query}"

    res = requests.post("http://localhost:11434/api/generate", json={
        "model": "gemma2:2b", # 今回ダウンロードしたモデル
        "prompt": prompt,
        "stream": False
    })
    end_gen = time.time()
    time_gen = end_gen - start_gen
    if res.status_code == 200:
        print(f"\n[AIの回答]\n{res.json()['response'].strip()}")
        print(f"ベクトル化にかかった時間: {time_embed:.3f} 秒 | 生成時間: {time_gen:.3f} 秒")
    else:
        print("Ollama APIでエラーが発生")

if __name__ == "__main__":
    run_hybrid()
    run_full_api()
    run_full_local()
