# prep.py — 3·4차시 실험 파일들이 같이 쓰는 함수 모음
#   load()             : train.csv, valid.csv 를 읽어 X(특성 30개), y(정답) 로 나눠 준다  (test.csv 는 읽지 않는다)
#   precision_at_k()   : 점수가 높은 순서로 위에서 K개를 잘라, 그 안에 진짜 피싱이 몇 % 인지 계산
#   record()           : 결과를 scoreboard.csv 에 한 줄 남긴다 (같은 이름이 있으면 새 결과로 바꾼다)
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RANDOM_STATE = 42
K_RATIO = 0.3              # 보안팀이 하루에 확인할 수 있는 비율 (주제 카드)


def load():
    train = pd.read_csv('data/train.csv')
    valid = pd.read_csv('data/valid.csv')
    Xtr, ytr = train.drop(columns=['class']), train['class']
    Xva, yva = valid.drop(columns=['class']), valid['class']
    return Xtr, ytr, Xva, yva


def k_of(y):
    # 그 묶음 크기의 30% (Valid 1,144행이면 343개)
    return int(len(y) * K_RATIO)


def top_k_index(score, k):
    # 점수가 높은 순서로 위에서 k개의 위치를 돌려준다
    # 점수가 같으면 원래 순서(= 들어온 순서)가 앞인 것을 먼저 둔다 (mergesort 는 같은 값의 순서를 유지)
    order = np.argsort(-np.asarray(score, dtype=float), kind='mergesort')
    return order[:k]


def precision_at_k(y, score, k):
    # 상위 k개 중 실제 피싱(1)의 비율
    y = np.asarray(y)
    return y[top_k_index(score, k)].mean()


def recall_at_k(y, score, k):
    # 전체 피싱 중에서 상위 k개 안에 들어온 비율 (놓친 피싱이 적을수록 높다)
    y = np.asarray(y)
    return y[top_k_index(score, k)].sum() / y.sum()


def record(name, ytr, score_tr, yva, score_va, path='scoreboard.csv'):
    k = k_of(yva)
    row = {
        '이름': name,
        'K': k,
        'Valid_Precision@K': round(precision_at_k(yva, score_va, k), 4),
        'Valid_K안_피싱수': int(np.asarray(yva)[top_k_index(score_va, k)].sum()),
        'Valid_Recall@K': round(recall_at_k(yva, score_va, k), 4),
        'Valid_AUC': round(roc_auc_score(yva, score_va), 4) if score_va is not None else None,
        'Train_Precision@K': round(precision_at_k(ytr, score_tr, k_of(ytr)), 4),
    }
    board = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if len(board):
        board = board[board['이름'] != name]          # 같은 이름은 새 결과로 바꿈
    board = pd.concat([board, pd.DataFrame([row])], ignore_index=True)
    board.to_csv(path, index=False)
    print(row)
    return row
