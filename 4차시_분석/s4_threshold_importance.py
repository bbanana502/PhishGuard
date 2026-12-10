# s4_threshold_importance.py — 최종 후보를 고르기 위한 비교 (후보 4개 모두, 3차시와 같은 설정)
# 이 파일은 차시 폴더 안에 있으므로, 맨 위 폴더에 있는 prep.py 를 찾을 수 있게 길을 알려 준다
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#   ② 임계값: '피싱이라고 부를 확률 기준'을 0.1~0.9 로 옮기며 Valid 정밀도·재현율을 본다
#        정밀도 = 피싱이라고 한 것 중 진짜 피싱 비율 / 재현율 = 진짜 피싱 중 잡아낸 비율
#   ③ 중요한 열: 모델이 판단할 때 어떤 열을 많이 봤는지 상위 10개
#        나무 모델 = feature_importances_ (그 열로 나눴을 때 얼마나 잘 갈렸는지 / 쓰인 횟수)
#        로지스틱 회귀 = 가중치(계수)의 크기. 모델마다 재는 방법이 달라 '순위'만 비교한다
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from prep import load, RANDOM_STATE

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

Xtr, ytr, Xva, yva = load()
models = {
    'LightGBM': LGBMClassifier(random_state=RANDOM_STATE, verbose=-1),
    'XGBoost': XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss'),
    '랜덤 포레스트': RandomForestClassifier(random_state=RANDOM_STATE),
    '로지스틱 회귀': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
}
thresholds = np.round(np.arange(0.1, 1.0, 0.1), 1)

fig1, ax1 = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
fig2, ax2 = plt.subplots(2, 2, figsize=(11, 8))
for (name, model), a1, a2 in zip(models.items(), ax1.ravel(), ax2.ravel()):
    model.fit(Xtr, ytr)
    p = model.predict_proba(Xva)[:, 1]

    # ② 임계값
    rows = []
    for t in thresholds:
        pred = (p >= t).astype(int)                       # 확률이 기준 이상이면 피싱이라고 부름
        rows.append({'임계값': t, '피싱이라고 한 수': pred.sum(),
                     '정밀도': precision_score(yva, pred, zero_division=0),
                     '재현율': recall_score(yva, pred)})
    tab = pd.DataFrame(rows).round(4)
    print(f'\n[{name}] 임계값별 Valid 정밀도·재현율'); print(tab.to_string(index=False))
    a1.plot(tab['임계값'], tab['정밀도'], 'o-', color='#5b8def', label='정밀도')
    a1.plot(tab['임계값'], tab['재현율'], 'o-', color='#d9534f', label='재현율')
    a1.set_title(name); a1.set_xlabel('임계값'); a1.legend(); a1.set_ylim(0.8, 1.01)

    # ③ 중요한 열
    if name == '로지스틱 회귀':
        imp = pd.Series(np.abs(model[-1].coef_[0]), index=Xtr.columns)
    else:
        imp = pd.Series(model.feature_importances_, index=Xtr.columns)
    top = (imp / imp.sum()).sort_values(ascending=False).head(10)   # 합이 1 이 되게 바꿔 비율로 봄
    print(f'[{name}] 중요한 열 상위 5개:', ', '.join(f'{c}({v:.3f})' for c, v in top.head(5).items()))
    a2.barh(top.index[::-1], top.values[::-1], color='#5b8def'); a2.set_title(name)

fig1.suptitle('임계값에 따른 Valid 정밀도·재현율'); fig1.tight_layout(); fig1.savefig('figures/05_threshold.png', dpi=150)
fig2.suptitle('모델이 많이 본 열 상위 10개 (모델 안에서의 비율)'); fig2.tight_layout(); fig2.savefig('figures/06_importance.png', dpi=150)
print('\n저장: figures/05_threshold.png, figures/06_importance.png')
