# s3_baseline.py — 모델 없이 만든 기준선 2개를 Valid 로 채점해 scoreboard.csv 에 남긴다
# 이 파일은 차시 폴더 안에 있으므로, 맨 위 폴더에 있는 prep.py 를 찾을 수 있게 길을 알려 준다
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#   ① 아무것도 안 함 : 들어온 순서(파일 순서) 그대로 위에서 K개를 확인
#   ② 사람 규칙      : 30개 체크 전부에서 '피싱 같음(-1)' 개수를 세어, 많은 사이트부터 확인
#                     HTTPS 는 0(믿기 어려운 인증서)도 '피싱 같음'으로 센다  (사용자 결정, 2026-12-08)
#                     점수가 같으면 들어온 순서대로 둔다
import numpy as np
from prep import load, record

Xtr, ytr, Xva, yva = load()


def nothing_score(X):
    # 앞에 있을수록 점수가 높게: 0번째 행이 가장 높고, 마지막 행이 가장 낮다
    return -np.arange(len(X))


def rule_score(X):
    phish_like = (X == -1)                        # 30개 열 각각 -1 이면 True
    phish_like['HTTPS'] = X['HTTPS'] <= 0         # HTTPS 는 -1 과 0 둘 다 피싱 같음
    return phish_like.sum(axis=1).values          # 사이트마다 '피싱 같음' 개수 (0~30점)


record('아무것도 안 함', ytr, nothing_score(Xtr), yva, nothing_score(Xva))
record('사람 규칙(30개 -1 개수)', ytr, rule_score(Xtr), yva, rule_score(Xva))
