# a_auto_block.py — 최종 판정 뒤 추가 분석 ②: '자동 차단' 기준 찾기 (Valid 만 사용, Test 는 읽지 않는다)
# 이 파일은 폴더 안에 있으므로, 맨 위 폴더에 있는 prep.py 를 찾을 수 있게 길을 알려 준다
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 자동 차단 = 확률이 아주 높은 사이트는 사람이 안 보고 바로 막는 것
#   기준: Valid 의 정상 사이트 중 가장 높은 확률보다 '더 높은' 사이트만 자동 차단 → 정상은 하나도 안 막힘
#   그 다음 남은 사이트 중 확률 높은 순으로 343개를 사람이 확인한다고 계산
import numpy as np
from xgboost import XGBClassifier
from prep import load, k_of, top_k_index, RANDOM_STATE

Xtr, ytr, Xva, yva = load()
model = XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss').fit(Xtr, ytr)   # 4차시와 같은 설정
p = model.predict_proba(Xva)[:, 1]
y = np.asarray(yva)
k = k_of(yva)
total_phish = y.sum()

max_normal = p[y == 0].max()                     # 정상 사이트가 받은 가장 높은 피싱 확률
auto = p > max_normal                            # 이것보다 높으면 자동 차단
auto_phish = y[auto].sum()
print(f'정상 사이트 중 가장 높은 확률: {max_normal:.4f} ({max_normal*100:.2f}%)')
print(f'→ 이보다 높은 사이트 자동 차단: {auto.sum()}개 (피싱 {auto_phish}개 / 정상 {auto.sum()-auto_phish}개)')

# 사람 확인: 자동 차단하고 남은 사이트 중 상위 343개
rest = np.where(~auto)[0]
human = rest[top_k_index(p[rest], k)]
human_phish = y[human].sum()
print(f'남은 사이트 중 사람이 확인하는 상위 {k}개 안 피싱: {human_phish}개')

before = y[top_k_index(p, k)].sum()
after = auto_phish + human_phish
print(f'\n하루에 막는 피싱 (전체 피싱 {total_phish}개 중)')
print(f'  사람 확인만 할 때      : {before}개 ({before/total_phish:.1%})')
print(f'  자동 차단 + 사람 확인  : {after}개 ({after/total_phish:.1%})')
print(f'  그날 못 막는 피싱      : {total_phish-before}개 → {total_phish-after}개')
