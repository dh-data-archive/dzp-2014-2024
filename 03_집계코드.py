# -*- coding: utf-8 -*-
"""
『당대작가평론』(2014-2024) 비평 지형도 — 집계 코드
입력: 01_문서별_라벨배정_K11_v8.csv (같은 폴더)
출력: ① 담론별 시기별 비중표(02_담론별_시기별_비중_K11_v8.csv로 저장, 그림 2의 수치)
      ② 인접 연도 JSD(그림 1의 수치)  ③ JSD 순열검정(3장의 p값)
      그림 1, 2는 ①, ②의 출력값을 시각화한 것이다.
실행 환경: Python 3.13, pandas 3.0, numpy 2.5, scipy 1.18. 실행에는 30초 안팎이 걸린다(순열검정 4만 회).

계산 기준
- 시기 구분: 1기 2014-2016, 2기 2017-2020, 3기 2021-2024
- 담론 비중: 시기별로 이질 사례를 제외한 논문 수(378·558·589편)를 분모로 함
- 순위: 공동 순위는 그 그룹의 첫 순위로 처리
- JSD: 각 논문을 소속 확률이 가장 높은 토픽과 그 라벨에 하나씩 배정한 뒤
       해마다의 분포로 계산. 토픽 단위 11개, 토픽·라벨 단위 40개
       (29개 라벨 + 토픽별 이질 사례 11개). 로그 밑 2, 발산값(거리의 제곱).
- 순열검정: 인접 두 해의 논문을 섞어 무작위로 다시 나누기 2,000회, 난수 시드 42
- 순열검정은 무작위 섞기를 쓰므로, 논문과 같은 p값을 얻으려면 01 파일의 행 순서를 바꾸지 않는다
"""
import pandas as pd, numpy as np
from scipy.spatial.distance import jensenshannon

df = pd.read_csv('01_문서별_라벨배정_K11_v8.csv')

# ① 담론별 시기별 비중 -------------------------------------------------
periods = ['1기', '2기', '3기']
labeled = df[df['라벨'] != '이질 사례']
den = labeled.groupby('시기').size()[periods]
ct = pd.crosstab([labeled['토픽'], labeled['라벨'], labeled['라벨명']], labeled['시기'])[periods]
share = (ct / den * 100).round(2)
rank = ct.rank(method='min', ascending=False).astype(int)
table = pd.concat([ct.add_suffix(' 편수'), ct.sum(axis=1).rename('합계'),
                   share.add_suffix(' 비중(%)'), rank.add_suffix(' 순위')], axis=1).reset_index()
anom = df[df['라벨'] == '이질 사례'].groupby('시기').size()[periods]
extra = pd.DataFrame([
    {'라벨명': '(참고) 이질 사례', **{f'{q} 편수': anom[q] for q in periods}, '합계': anom.sum()},
    {'라벨명': '(참고) 비중 계산 분모(이질 사례 제외)', **{f'{q} 편수': den[q] for q in periods}, '합계': den.sum()}])
out = pd.concat([table, extra], ignore_index=True)
for c in out.columns:
    if c.endswith('순위') or c.endswith('편수') or c == '합계':
        out[c] = out[c].astype('Int64')
out.to_csv('02_담론별_시기별_비중_K11_v8.csv', index=False, encoding='utf-8-sig')
print('분모(이질 사례 제외):', den.to_dict())
print(table.to_string(index=False), '\n')

# ② 인접 연도 JSD -------------------------------------------------------
def jsd(a, b, units):
    pa = pd.Series(a).value_counts().reindex(units, fill_value=0).values
    pb = pd.Series(b).value_counts().reindex(units, fill_value=0).values
    return jensenshannon(pa / pa.sum(), pb / pb.sum(), base=2) ** 2

years = sorted(df['연도'].unique())
units_of = {'토픽(11)': '토픽', '토픽·라벨(40)': '토픽_라벨'}

# ③ 순열검정 ------------------------------------------------------------
N = 2000
rng = np.random.default_rng(42)
rows = []
for name, col in units_of.items():
    units = sorted(df[col].unique())
    for y in years[:-1]:
        a = df[df['연도'] == y][col].values
        b = df[df['연도'] == y + 1][col].values
        obs = jsd(a, b, units)
        pool = np.concatenate([a, b])
        null = np.empty(N)
        for i in range(N):
            rng.shuffle(pool)
            null[i] = jsd(pool[:len(a)], pool[len(a):], units)
        p = (np.sum(null >= obs) + 1) / (N + 1)
        rows.append([name, f'{y}→{y+1}', round(obs, 3), round(null.mean(), 3),
                     round(np.quantile(null, 0.95), 3), round(p, 3)])

res = pd.DataFrame(rows, columns=['단위', '구간', '실제 JSD', '우연 평균', '우연 95% 상한', 'p값'])
print(res.to_string(index=False))
print('\n경계 판단 대상은 2015→2016~2022→2023의 8개 구간이며, Bonferroni 기준은 0.05/8 ≒ 0.006')
