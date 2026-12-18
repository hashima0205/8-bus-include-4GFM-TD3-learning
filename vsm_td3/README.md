# 8母線・4台のGFMの過渡安定性解析

VSM制御の8母線系統で、加速脱調・減速脱調の安全確率を推定する。PythonのMulti-Critic TD3とJuliaの時間応答計算を標準入出力で接続する。行動は0に固定し、運転点ごとのリスクを評価する。

## 環境の準備

Linux、Python 3.13、Julia 1.12.5で動作確認。以降はこの `vsm_td3/` ディレクトリで実行する。日本語図には TakaoGothic と TakaoPGothic（Ubuntu の fonts-takao-gothic）、または Noto Sans CJK JP を使う。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare_model.py
julia --project=model -e 'using Pkg; Pkg.instantiate()'
```

モデルの出典は [uhyogo-epa/GFM-deceleration](https://github.com/uhyogo-epa/GFM-deceleration/tree/73495ab06faa49639c3d0a2c7abcde6b6f45223d)。初回は固定コミットから11ファイルを取得し、model.sha256 と照合する。手元に同じ版があれば `python prepare_model.py --source /path/to/GFM-deceleration` も使える。model/fast では電流制限の正則化定数の読み出しをループ外に移す。出典とライセンスは上記リポジトリと model/docs/licenses/PowerDynamics.txt を参照。

## 動作確認

```bash
python test_vsm_schedule.py
python test_vsm_random.py
bash run_vsm.sh --out logs/check --episodes 40 --workers 4
julia --project=model -t 4 grid.jl
python plots/render.py --run logs/check --episodes 40
```

40回は動作確認用。出力先は新しいディレクトリを指定する。Julia実行ファイルは環境変数 VSM_JULIA で指定できる。既定の学習はCPUで行う。

## 学習・再開

```bash
bash run_vsm.sh --out logs/run1 --episodes 100000 --workers 36 --seed 0 --update-every 2
```

36は実験時のJuliaスレッド数。空きCPUに合わせて変更する。初期収集は30有効エピソードかつ500遷移超。以降、全スレッド通算2遷移に1回Criticを更新し、4更新に1回ActorとTargetを更新する。割引率1、バッチ256、Replay Buffer 10,000。入力は27次元。残り時間は秒数を10で割る。設定は params.json、各試行は episodes.csv に記録する。

中断した場合は自分の実行で保存した信頼できる resume.pt を使う。これには重み、Adam、Target、Replay Buffer、乱数状態、カウンタが含まれる。100回ごとと最終回に更新する。元の episodes.csv も同じフォルダに残す。シードと更新間隔を揃え、総目標回数と別の出力先を指定する。

```bash
bash run_vsm.sh --out logs/run2 --episodes 100000 --workers 36 --seed 0 --update-every 2 --resume logs/run1/resume.pt
```

旧実験では72,000回目の重みから再開した。旧形式にはAdamとTargetが保存されておらず、経験データは過去の試行から復元し、Adamは初期化、Targetは保存済み重みから復元した。新規の連続学習とは更新履歴が異なる。旧重みや実験ログはこのリポジトリに含めていない。

## 評価とヒートマップ

```bash
julia --project=model -t 4 grid.jl
python plots/render.py --run logs/run1 --episodes 20000 40000 60000 80000 100000
julia --project=model -t 36 monte_carlo.jl 100
python plots/render.py --mc
```

- grid.jl は基準負荷の事故前平衡点から20秒評価用の状態を作る。再開前後の重みを併用する場合は `--run logs/run1 --run logs/run2` とする。最終回のみなら `--episodes 100000` を指定する。
- Monte Carlo は21×30点を各100試行。末尾の100を1にすると1巡のみ。output/mc/round_*.csv がある回は再使用する。条件変更時には古い結果を別の場所に移す。途中で集計した場合は safety.csv の n を確認する。
- output/figures に個別図、左右比較図、カラーバー、5時点を指定した場合の学習過程をPDFとPNGで保存する。共通の図は基準Gが2.580～2.605の範囲。黄色は高い安全確率。TD3では各方向の 1 − Q1 を用いる。MCの neither と both_slips はそれぞれ両方向を回避した割合と両方向が発生した割合で、後者の黄色は高い発生確率を示す。
- output/safety_100000.csv などにTD3の全評価点、output/mc/safety.csv にMCの全運転点を出力する。

## 事故時の時間応答

```bash
julia --project=model -t 4 plots/sim.jl
python plots/plot.py
```

Pset1 が0.5または0.8、G が2.59または2.60の4条件。事故コンダクタンス20 pu、継続時間0.2秒。端子電圧、系統側電流、内部位相角、角速度を plots/data、plots/pdf、plots/png と plots/8bus_time_simulation.pdf に出力する。加速単独の位相角図は上限50 rad。元のCSVは切り詰めない。

## 実験条件

- VSM の H = 2.5 s、mp = 0.05、D1 = 0、D2 = 100。L2のアドミタンスは5.03 pu。Bus 4で1秒に事故発生、事故除去時にL7を開放。
- 学習ではGFM 1の指令値を0.50～1.00、Bus 5の基準負荷コンダクタンスを2.550～2.605から一様抽出。B = 1。実負荷は基準値に標準偏差0.005の正規誤差を加算。初期観測には基準値を用いる。
- 事故コンダクタンスは15～25の一様分布。継続時間は平均0.20秒、標準偏差0.02秒の正規分布で0～1秒の内側に制限。MCでは同じ不確実性を使い基準Gを2.580～2.609とする。
- 観測は1秒ごと。学習ホライゾンは平均20秒、標準偏差3秒の正規乱数を10～30秒に制限して整数化。MCは20秒固定。
- Juliaの積分ステップで事故前からの位相変化を判定。GFM 1が+2π以上で加速、GFM 2・3・7のいずれかが−2π以下で減速。各方向の初回だけ報酬1を与え、対応する将来価値の加算を終了。両方向の検出またはホライゾン到達で遷移列を終了する。
