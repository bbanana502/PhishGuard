# 03_split.py — clean.csv 를 Train / Valid / Test = 6 : 2 : 2 로 나눈다
# stratify: 세 묶음의 피싱 비율이 똑같이 유지되도록 나눈다
# 주의: test.csv 는 여기서 '쓰기'만 한다. 읽는 코드는 최종 판정 때 한 곳에서만 만든다.
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv('data/clean.csv')

# 먼저 20% 를 Test 로 떼고, 남은 80% 중 1/4(=전체의 20%) 를 Valid 로 뗀다
rest, test = train_test_split(df, test_size=0.2, stratify=df['class'], random_state=42)
train, valid = train_test_split(rest, test_size=0.25, stratify=rest['class'], random_state=42)

for name, part in [('train', train), ('valid', valid), ('test', test)]:
    part.to_csv(f'data/{name}.csv', index=False)
    print(f"{name:5s} {len(part):5d}행  피싱 {part['class'].sum():4d}개  비율 {part['class'].mean():.4f}")

# 예산 K = Valid 의 30% (보안팀이 하루에 확인할 수 있는 양)
K = int(len(valid) * 0.3)
print('예산 K =', K, '개 (Valid', len(valid), '× 0.3)')
