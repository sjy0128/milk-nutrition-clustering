"""학습과 검증만 수행합니다. 시험 데이터는 열지 않습니다."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score, silhouette_samples
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

threadpool_limits(1)
train, valid = [pd.read_csv(f'data/{s}.csv') for s in ('train', 'valid')]
assert not set(train.company) & set(valid.company)
cols = ['protein','fat','carb']
a, b = train[cols], valid[cols]
scores = []
print(train[cols+['sugar','sat']].corr().round(3))


def fit(k=3, log=True, std=True, gmm=False, seed=42, record=True):
    steps = []
    if log:
        steps.append(FunctionTransformer(np.log1p))
    if std:
        steps.append(StandardScaler())
    model = (GaussianMixture if gmm else KMeans)(k, n_init=12, random_state=seed)
    pipe = make_pipeline(*steps, model).fit(a)
    x, y = (pipe[:-1].transform(t) if steps else t.to_numpy() for t in (a,b))
    u, v = pipe.predict(a), pipe.predict(b)
    if record:
        scores.append([type(model).__name__, log, std, k, silhouette_score(x,u),
                       silhouette_score(y,v), '/'.join(map(str,np.bincount(v,minlength=k)))])
    return x, y, u, v


fit(log=False, std=False)
fit(log=False)
fit(std=False)
x, y, u, v = fit()
fit(gmm=True)
for k in [2,4,5,6]:
    fit(k)
s = pd.DataFrame(scores, columns='model log scale k train valid counts'.split())
s.to_csv('scoreboard.csv', index=False, float_format='%.6f')
print(s)
print('ARI', [adjusted_rand_score(v,fit(seed=i,record=False)[3]) for i in range(10)])
print(pd.crosstab(valid['sub'],v))
print(a.groupby(u).mean())
cases = valid[['name','sub']+cols].assign(group=v, silhouette=silhouette_samples(y,v))
print(cases.nsmallest(2,'silhouette').to_string(index=False))
cases.to_csv('data/validation_results.csv',index=False)
fig, axes = plt.subplots(3,2,figsize=(12,12),layout='constrained')
for ax, col, edges in zip(axes[0], ['fat','carb'], [[0,1,2,3,4],[0,4,6,8,10]]):
    counts = pd.cut(a[col],edges+[np.inf],include_lowest=True).value_counts(sort=False)
    labels = [f'{i}–{j}' for i,j in zip(edges,edges[1:])] + [f'>{edges[-1]}']
    ax.bar_label(ax.bar(labels,counts,color='#207c81'),padding=3)
    ax.set(title=f'Train / {col} (g per 100 mL)',ylim=(0,510),ylabel='Products')
rank = s.iloc[:5].assign(label=['Raw','Standard','Log','Log + standard','GMM log + standard']).sort_values('valid')
ax = axes[1,0]
ax.bar_label(ax.barh(rank.label,rank.valid,color='#396b96'),fmt='%.4f',padding=3)
ax.set(title='Validation silhouette / k = 3',xlim=(0,.8))
sweep = s.iloc[[5,3,6,7,8]]
ax = axes[1,1]
for split in ['train','valid']:
    ax.plot(sweep.k,sweep[split],'o-',label=split)
ax.legend()
ax.set(title='Log + standard / K-Means',xlabel='k',ylabel='Silhouette',xticks=range(2,7))
pca = PCA(2).fit(x)
for ax, points, labels, name in zip(axes[2],[x,y],[u,v],['Train','Validation']):
    coords = pca.transform(points)
    for i,color in enumerate(['#34669c','#cc652d','#13816d']):
        ax.scatter(*coords[labels==i].T,s=20,alpha=.65,label='ABC'[i],color=color)
    ax.legend()
    ax.set(title=name,xlabel='PC1 (%.1f%%)'%(100*pca.explained_variance_ratio_[0]),
           ylabel='PC2 (%.1f%%)'%(100*pca.explained_variance_ratio_[1]))
fig.savefig('figures.png',dpi=150)
