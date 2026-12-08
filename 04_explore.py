# 04_explore.py — Train 만 보고 탐색 그래프 2개를 그린다 (Valid·Test 는 보지 않는다)
# 그래프 1: 각 열이 정답(피싱=1)과 얼마나 같이 움직이는지 → 너무 강한 열은 누수 의심
# 그래프 2: 가장 강한 열 6개에서, 값(-1/0/1)마다 피싱 비율이 얼마인지
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'AppleGothic'      # 맥에서 한글이 깨지지 않게
plt.rcParams['axes.unicode_minus'] = False       # 마이너스 기호가 깨지지 않게

train = pd.read_csv('data/train.csv')
feat = [c for c in train.columns if c != 'class']

# 상관계수: -1 ~ 1. 0 에서 멀수록 그 열 하나만으로 정답을 잘 맞힌다는 뜻
# (원본 값은 -1 이 '피싱 쪽 특징'이고 정답은 피싱=1 이라, 대부분 음수로 나온다)
corr = train[feat].corrwith(train['class']).sort_values()
print('정답과의 상관계수 (Train, 0 에서 먼 순서 상위 10개)')
print(corr.reindex(corr.abs().sort_values(ascending=False).index).head(10).round(3).to_string())

# 열 하나만으로 맞혀 볼 때의 최고 정확도 — 1.0 에 가까우면 정답을 미리 알려 주는 열(누수) 의심
best = {}
for c in feat:
    rate = train.groupby(c)['class'].mean()               # 값마다 피싱 비율
    guess = train[c].map(rate > 0.5).astype(int)          # 피싱이 더 많은 값이면 피싱이라고 찍기
    best[c] = (guess == train['class']).mean()
best = pd.Series(best).sort_values(ascending=False)
print('\n열 하나로만 맞힐 때 정확도 상위 5개 (Train)')
print(best.head(5).round(4).to_string())

# 그래프 1
fig, ax = plt.subplots(figsize=(7, 8))
ax.barh(corr.index, corr.values, color=['#d9534f' if v < 0 else '#5b8def' for v in corr.values])
ax.axvline(0, color='gray', lw=0.8)
ax.set_title('각 열과 정답(피싱=1)의 상관계수 — Train')
ax.set_xlabel('상관계수 (음수: 값이 -1 일수록 피싱)')
plt.tight_layout(); plt.savefig('figures/01_corr_with_class.png', dpi=150); plt.close()

# 그래프 2
top6 = corr.abs().sort_values(ascending=False).index[:6]
fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharey=True)
for ax, c in zip(axes.ravel(), top6):
    rate = train.groupby(c)['class'].agg(['mean', 'size'])
    ax.bar(rate.index.astype(str), rate['mean'], color='#9ca3af')
    for x, (m, n) in enumerate(zip(rate['mean'], rate['size'])):
        ax.text(x, m + 0.02, f'{m:.2f}\n({n}개)', ha='center', fontsize=8)
    ax.axhline(train['class'].mean(), color='#d9534f', ls='--', lw=1)   # 전체 피싱 비율
    ax.set_title(c); ax.set_ylim(0, 1.25)
axes[0, 0].set_ylabel('피싱 비율'); axes[1, 0].set_ylabel('피싱 비율')
fig.suptitle('상관이 가장 강한 열 6개 — 값별 피싱 비율 (빨간 점선: 전체 평균)')
plt.tight_layout(); plt.savefig('figures/02_top6_phish_rate.png', dpi=150); plt.close()
print('\n저장: figures/01_corr_with_class.png, figures/02_top6_phish_rate.png')
