import os
from google import genai
from dotenv import load_dotenv
import sys

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("エラー: GEMINI_API_KEYが設定されていません。", file=sys.stderr)
    sys.exit(1)

client = genai.Client(api_key=GEMINI_API_KEY)

print("利用可能なモデルの一覧を取得します...\n")

# 利用可能なモデルをリストアップ
for model in client.models.list():
    # モデルの属性を確認
    print(f"モデル名: {model.name}")
    print(f"利用可能な属性: {dir(model)}\n")
    break  # 最初のモデルだけ確認
