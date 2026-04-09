import time
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv
import os

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

tasks = [
    "タスク: 面接の準備。ステータス: 完了。日付: 2025-10-11",
    "タスク: ネットワーク概論の復習。ステータス: 進行中。日付: 2025-10-19",
    "タスク: bambooshootプロジェクトのAPI実装。ステータス: 未完了。日付: 未定",
    "タスク: スーパーへの買い物。ステータス: 完了。日付: 2025-10-20"
]
query = "最近のIT関連の学習やプロジェクトの進捗をまとめてフィードバックして。"

print("="*50)
print("エンベディング速度の検証")
print("="*50)

# 検証1: 前回の状態
# 毎回ディスクからモデルを読み込むため遅い???
print("\n検証1：リクエストのたびにローカルモデルを読み込む場合")
start_time = time.time()

# ここでモデルのロード処理が走る（おもいなあ）
embedder_cold = SentenceTransformer('intfloat/multilingual-e5-small')
embedder_cold.encode(tasks)
embedder_cold.encode([query])

elapsed = time.time() - start_time
print(f"処理時間: {elapsed:.4f} 秒")


# 検証2: 本番環境の出想定
# アプリ起動時に1回だけメモリに読み込んでおく
print("\n[システム起動中...] ローカルモデルをメモリに読み込みます (FastAPIの起動を想定)")
# アプリ起動時でロードしておく
global_embedder = SentenceTransformer('intfloat/multilingual-e5-small')
print("[システム起動完了] 準備できたよ〜")

print("\n検証2-A： 事前読み込み済みのローカルモデルでの処理（1回目のリクエスト）")
start_time = time.time()
# すでにメモリにあるモデルを使うから計算だけが行われる
global_embedder.encode(tasks)
global_embedder.encode([query])
elapsed = time.time() - start_time
print(f"処理時間: {elapsed:.4f} 秒")

print("\n検証2-B：事前読み込み済みのローカルモデルでの処理（2回目のリクエスト）")
start_time = time.time()
global_embedder.encode(tasks)
global_embedder.encode([query])
elapsed = time.time() - start_time
print(f"処理時間: {elapsed:.4f} 秒")



# 検証3: Gemini APIによるベクトル化（比較用）
print("\n検証3：Gemini APIを使ってベクトル化する場合（ネットワーク通信あり）")
client = genai.Client(api_key=GEMINI_API_KEY)

start_time = time.time()
task_embs = [
    client.models.embed_content(model="gemini-embedding-001", contents=t).embeddings[0].values
    for t in tasks
]
client.models.embed_content(model="gemini-embedding-001", contents=query)
elapsed = time.time() - start_time
print(f"処理時間: {elapsed:.4f} 秒")
print("="*50)
