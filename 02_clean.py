# 02_clean.py — 원본을 정리해서 data/clean.csv 로 저장한다
# 여기서 하는 일은 '정해진 규칙으로 고치는 작업'뿐이라 분할 전에 해도 된다.
# (평균·중앙값처럼 데이터에서 숫자를 배우는 작업은 하지 않는다)
import pandas as pd

df = pd.read_csv('data/raw/phishing.csv')
print('원본', df.shape)

# 1) Index 는 그냥 행 번호라서 특성에서 뺀다
df = df.drop(columns=['Index'])

# 2) 완전히 같은 행(30개 특성 + 정답까지 똑같음)은 한 줄만 남긴다
#    중복을 남겨 두면 같은 사이트가 Train 과 Valid/Test 에 동시에 들어가 점수가 부풀 수 있다
before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print('완전 중복 제거', before - len(df), '행 → 남은 행', len(df))

# 3) 특성 30개는 똑같은데 정답만 다른 행(피싱 1개 + 정상 1개 짝)은 짝 전체를 지운다
#    (사용자 결정, 2026-12-08) 30개 체크로는 어느 쪽이 맞는지 알 수 없는 행이라 학습·채점에서 뺀다
#    keep=False: 짝 중 하나만 남기지 않고 둘 다 표시한다
feat = [c for c in df.columns if c != 'class']
conflict = df.duplicated(subset=feat, keep=False)
df = df[~conflict].reset_index(drop=True)
print('특성은 같고 정답만 다른 행 삭제', conflict.sum(), '행 → 남은 행', len(df))

# 4) 정답 바꾸기: 원본은 -1 = 피싱, 1 = 정상 → 찾으려는 쪽(피싱)을 1 로
df['class'] = (df['class'] == -1).astype(int)
print('피싱(1)', df['class'].sum(), '/ 정상(0)', (df['class'] == 0).sum(),
      f"/ 피싱 비율 {df['class'].mean():.4f}")

df.to_csv('data/clean.csv', index=False)
print('저장: data/clean.csv', df.shape)
