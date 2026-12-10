# s5_final_test.py — 최종 판정: test.csv 를 읽는 프로젝트 유일한 파일. 딱 한 번만 실행한다
# 이 파일은 차시 폴더 안에 있으므로, 맨 위 폴더에 있는 prep.py 를 찾을 수 있게 길을 알려 준다
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 사용자가 '최종 판정'이라고 지시한 뒤(2026-12-08) 실행. 결과를 보고 모델을 다시 고치지 않는다
# 모델: 사용자가 4차시에 고른 XGBoost, 3·4차시와 같은 설정, Train 으로만 학습
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix
from xgboost import XGBClassifier
from prep import load, k_of, top_k_index, precision_at_k, recall_at_k, RANDOM_STATE

Xtr, ytr, _, _ = load()
test = pd.read_csv('data/test.csv')                       # ← test.csv 를 읽는 유일한 줄
Xte, yte = test.drop(columns=['class']), test['class']

model = XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss').fit(Xtr, ytr)
p = model.predict_proba(Xte)[:, 1]
K = k_of(yte)

print(f'Test {len(yte)}개 · 그중 피싱 {yte.sum()}개 · K = {K}')
print(f'Test Precision@K {precision_at_k(yte, p, K):.4f}  (상위 {K}개 중 피싱 {int(np.asarray(yte)[top_k_index(p, K)].sum())}개)')
print(f'Test Recall@K    {recall_at_k(yte, p, K):.4f}')
print(f'Test AUC         {roc_auc_score(yte, p):.4f}')
cm = confusion_matrix(yte, (p >= 0.5).astype(int), labels=[1, 0])
print(f'기준 0.5 혼동행렬: 맞힌 피싱 {cm[0,0]} / 놓친 피싱(FN) {cm[0,1]} / 잘못 잡은 정상(FP) {cm[1,0]} / 맞힌 정상 {cm[1,1]}')
