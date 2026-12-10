# s4_overfit.py — 과적합 실험: 의사결정나무의 깊이(max_depth)만 1~20 으로 바꿔 본다
# 이 파일은 차시 폴더 안에 있으므로, 맨 위 폴더에 있는 prep.py 를 찾을 수 있게 길을 알려 준다
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 깊이 = 나무가 '질문'을 몇 번까지 이어서 할 수 있는지. 깊을수록 Train 을 더 자세히 외울 수 있다
# Train 점수와 Valid 점수를 나란히 그려서, 둘이 벌어지기 시작하는 곳(= 외우기만 하는 곳)을 찾는다
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score
from prep import load, precision_at_k, k_of, RANDOM_STATE

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

Xtr, ytr, Xva, yva = load()
rows = []
for depth in range(1, 21):
    tree = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE).fit(Xtr, ytr)
    ptr, pva = tree.predict_proba(Xtr)[:, 1], tree.predict_proba(Xva)[:, 1]
    rows.append({'깊이': depth,
                 'Train_P@K': precision_at_k(ytr, ptr, k_of(ytr)), 'Valid_P@K': precision_at_k(yva, pva, k_of(yva)),
                 'Train_AUC': roc_auc_score(ytr, ptr), 'Valid_AUC': roc_auc_score(yva, pva)})
res = pd.DataFrame(rows).round(4)
print(res.to_string(index=False))
best = res.loc[res['Valid_AUC'].idxmax()]
print(f"\nValid AUC 가 가장 높은 깊이: {int(best['깊이'])} (Valid AUC {best['Valid_AUC']}, Train AUC {best['Train_AUC']})")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, m in zip(axes, ['P@K', 'AUC']):
    ax.plot(res['깊이'], res[f'Train_{m}'], 'o-', color='#9ca3af', label='Train')
    ax.plot(res['깊이'], res[f'Valid_{m}'], 'o-', color='#5b8def', label='Valid')
    ax.axvline(best['깊이'], color='#d9534f', ls='--', lw=1, label=f"Valid AUC 최고 (깊이 {int(best['깊이'])})")
    ax.set_xlabel('나무 깊이 (max_depth)'); ax.set_title(f'깊이에 따른 {m}'); ax.set_xticks(range(1, 21)); ax.legend()
axes[0].set_ylabel('점수')
plt.tight_layout(); plt.savefig('figures/04_overfit_depth.png', dpi=150); plt.close()
print('저장: figures/04_overfit_depth.png')
