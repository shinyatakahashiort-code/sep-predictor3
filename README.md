# 小児SE_p予測システム

MLPとアンサンブル平均の2つのモデルで予測します。

## ファイル構成
- `app.py`: メインアプリケーション
- `model_*.pkl`: 10個の訓練済みモデル
- `scaler.pkl`: データスケーラー
- `model_info.json`: モデル情報
- `requirements.txt`: 必要パッケージ

## デプロイ方法
1. 全ファイルをGitHubにアップロード
2. Streamlit Cloudでデプロイ
