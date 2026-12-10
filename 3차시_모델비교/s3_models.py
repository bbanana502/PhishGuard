# s3_models.py — 모델 6개를 Train 으로 학습하고, 모두 같은 Valid 로 채점해 scoreboard.csv 에 남긴다
# 이 파일은 차시 폴더 안에 있으므로, 맨 위 폴더에 있는 prep.py 를 찾을 수 있게 길을 알려 준다
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 모델은 '피싱일 확률'을 내고, 확률 높은 순으로 위에서 K(=343)개를 잘라 채점한다
# 로지스틱 회귀·KNN 은 열마다 눈금을 맞추는 스케일링(StandardScaler)을 Pipeline 으로 묶는다
#   → 스케일링 기준값(평균·표준편차)은 fit 할 때 Train 에서만 구해진다
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from prep import load, record, RANDOM_STATE

Xtr, ytr, Xva, yva = load()

models = {
    '로지스틱 회귀': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    'KNN': make_pipeline(StandardScaler(), KNeighborsClassifier()),
    '의사결정나무': DecisionTreeClassifier(random_state=RANDOM_STATE),
    '랜덤 포레스트': RandomForestClassifier(random_state=RANDOM_STATE),
    'XGBoost': XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss'),
    'LightGBM': LGBMClassifier(random_state=RANDOM_STATE, verbose=-1),
}

for name, model in models.items():
    model.fit(Xtr, ytr)                                   # Train 으로만 학습
    record(name, ytr, model.predict_proba(Xtr)[:, 1],      # 피싱(1)일 확률
           yva, model.predict_proba(Xva)[:, 1])
