# b_no_https.py — 최종 판정 뒤 추가 분석 ③: HTTPS 열을 빼고 학습하면 점수가 얼마나 떨어지나 (Valid 만, Test 는 읽지 않는다)
# 이 파일은 폴더 안에 있으므로, 맨 위 폴더에 있는 prep.py 를 찾을 수 있게 길을 알려 준다
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 이유: 모델이 HTTPS 한 열에 많이 기대는데(중요도 0.40), 요즘은 피싱도 HTTPS 를 쓰는 경우가 많다
#       HTTPS 가 없어도 다른 29개 열로 피싱을 찾을 수 있는지 확인한다
import pandas as pd
from xgboost import XGBClassifier
from prep import load, record, RANDOM_STATE

Xtr, ytr, Xva, yva = load()
Xtr, Xva = Xtr.drop(columns=['HTTPS']), Xva.drop(columns=['HTTPS'])     # HTTPS 열만 뺌 (나머지 29개)

model = XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss').fit(Xtr, ytr)   # 4차시와 같은 설정
record('XGBoost (HTTPS 뺌)', ytr, model.predict_proba(Xtr)[:, 1], yva, model.predict_proba(Xva)[:, 1])

imp = pd.Series(model.feature_importances_, index=Xtr.columns).sort_values(ascending=False)
print('\nHTTPS 를 뺀 뒤 모델이 많이 본 열 상위 5개')
print(imp.head(5).round(3).to_string())
