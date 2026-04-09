# RAG Architecture Verification for salmon-ai

## 概要

本リポジトリは、タスク管理・振り返りAIアプリ `salmon-ai` に最適なRAG（検索拡張生成）アーキテクチャを選定するための概念実証および速度検証スクリプトをまとめたものです。

ユーザーのデータ蓄積に伴う **「APIトークンコストの指数関数的な高騰」** と **「レスポンスの遅延」** を解決するため、複数のエンベディングモデルとLLMの組み合わせを比較検証しました。

## 検証ファイル

- `poc_rag.py` : 3つの異なるアーキテクチャ（ハイブリッド、フルAPI、フルローカル）における検索精度と生成テキストの品質（トーン＆マナー）を比較するスクリプト。
- `speed_test.py` : ローカルエンベディングモデルの「コールドスタート」と「ウォームスタート（オンメモリ）」の処理速度を実測し、API通信との速度比較を行うスクリプト。

## 検証したアーキテクチャ

検証では、以下の3パターンを実装して比較を行いました。

### 1. ハイブリッド構成

- **エンベディング:** `intfloat/multilingual-e5-small` (Local / 384次元)
- **文章生成:** `gemini-2.5-flash` (API)

### 2. フルAPI構成

- **エンベディング:** `gemini-embedding-001` (API)
- **文章生成:** `gemini-2.5-flash` (API)

### 3. フルローカル構成

- **エンベディング:** `intfloat/multilingual-e5-small` (Local)
- **文章生成:** `gemma2:2b` (Local via Ollama)

## 検証結果

1. **検索精度の証明**
   約130MBの軽量ローカルモデル（`e5-small`）でも、APIモデルと遜色ない精度で、クエリに関連するコンテキストを正確に抽出できることを確認しました。
2. **処理速度のカラクリ（オンメモリの優位性）**
   `speed_test.py` の実測により、ローカルモデルの「遅さ」はディスクからの読み込み（約6.9秒）が原因であることが判明しました。FastAPIなどの起動時にモデルをメモリに保持（ウォームスタート）した場合、**約0.03〜0.05秒** という爆速で処理が完了し、Gemini APIの通信ラグ（約2.3秒）を圧倒的に凌駕しました。
3. **対話品質の維持**
   トーンを維持するためには、現在の軽量ローカルLLMよりも `gemini-2.5-flash` の方が共感性の高い出力が可能でした。

## 結論

今回は簡単なダミーデータとクエリを使用しているため、実際のユーザーデータや複雑なクエリではさらに差が出る可能性がありますが、コスト、速度、UXの全方位において最も優れていた **「ハイブリッド構成（Local Embedding × API LLM）」** を `salmon-ai` の本番環境でも検証してみます。

## 実行方法

```bash
# リポジトリのクローン
git clone [https://github.com/ashilal1/rag-verification.git](https://github.com/ashilal1/rag-verification.git)
cd rag-verification

# 仮想環境の作成と有効化
python3 -m venv venv
source venv/bin/activate

# 依存ライブラリのインストール
# (※ sentence-transformers, google-genai, numpy等が必要です)
pip install sentence-transformers google-genai numpy

# 検証スクリプトの実行
python3 poc_rag.py
python3 speed_test.py
```
