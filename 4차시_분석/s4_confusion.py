# s4_confusion.py — 최종 후보 XGBoost 의 혼동행렬 (보고서 필수 그림)
# 이 파일은 차시 폴더 안에 있으므로, 맨 위 폴더에 있는 prep.py 를 찾을 수 있게 길을 알려 준다
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 혼동행렬: 실제(피싱/정상) × 예측(피싱/정상) 네 칸에 몇 개씩 들어갔는지 센 표
#   왼쪽 그림 = 확률 0.5 이상이면 피싱이라고 부를 때
#   오른쪽 그림 = 보안팀 방식: 확률 높은 상위 K(343)개만 피싱으로 보고 확인할 때
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from xgboost import XGBClassifier
from prep import load, k_of, top_k_index, RANDOM_STATE

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

Xtr, ytr, Xva, yva = load()
model = XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss').fit(Xtr, ytr)
p = model.predict_proba(Xva)[:, 1]

pred_05 = (p >= 0.5).astype(int)
pred_k = np.zeros(len(yva), dtype=int)
pred_k[top_k_index(p, k_of(yva))] = 1                 # 상위 343개만 1(피싱)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, pred, title in [(axes[0], pred_05, '기준 0.5'), (axes[1], pred_k, f'상위 K={k_of(yva)}개만 확인')]:
    cm = confusion_matrix(yva, pred, labels=[1, 0])   # 피싱을 첫 줄·첫 칸에 둠
    ConfusionMatrixDisplay(cm, display_labels=['피싱', '정상']).plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_xlabel('모델 예측'); ax.set_ylabel('실제'); ax.set_title(f'XGBoost — {title}')
    tp, fn, fp, tn = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    print(f'[{title}] 맞힌 피싱 {tp} / 놓친 피싱(FN) {fn} / 잘못 잡은 정상(FP) {fp} / 맞힌 정상 {tn}')
plt.tight_layout(); plt.savefig('figures/07_confusion.png', dpi=150); plt.close()
print('저장: figures/07_confusion.png')
