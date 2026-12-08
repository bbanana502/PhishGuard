# 07_scoreboard_plot.py — scoreboard.csv 를 막대그래프로 그린다 (보고서 필수 그림: 순위표 막대그래프)
# 회색 = 기준선(모델 없이), 파란색 = 모델. 막대 옆 숫자 = 상위 K개 안 진짜 피싱 수
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

board = pd.read_csv('scoreboard.csv').sort_values('Valid_Precision@K')
baseline = board['이름'].isin(['아무것도 안 함', '사람 규칙(30개 -1 개수)'])
K = int(board['K'].iloc[0])

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(board['이름'], board['Valid_Precision@K'],
        color=['#9ca3af' if b else '#5b8def' for b in baseline])
for y, (p, n) in enumerate(zip(board['Valid_Precision@K'], board['Valid_K안_피싱수'])):
    ax.text(p + 0.01, y, f'{p:.3f} ({n}/{K}개)', va='center', fontsize=9)
ax.set_xlim(0, 1.25)
ax.set_xlabel(f'Valid Precision@K (상위 {K}개 중 진짜 피싱 비율)')
ax.set_title('순위표 — 회색: 기준선, 파란색: 모델')
plt.tight_layout(); plt.savefig('figures/03_scoreboard.png', dpi=150); plt.close()
print('저장: figures/03_scoreboard.png')
