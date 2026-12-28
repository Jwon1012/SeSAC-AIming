import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def draw_data(X_data, y_data):
  colors = ['red', 'green']
  target_name = ['0', '1']
  plt.figure(figsize=(3,3))
  for color, i, target_name in zip(colors, [0, 1], target_name):
      plt.scatter(X_data[y_data == i, 0], X_data[y_data == i, 1], color=color, label=target_name)
  plt.legend(loc='best', scatterpoints=1)
  plt.show()
  
def plot_decision_boundary(X, y, classifier, title):
    # 메쉬 그리드 생성
    X1, X2 = np.meshgrid(np.arange(start=X[:, 0].min() - 1, stop=X[:, 0].max() + 1, step=0.01),
                         np.arange(start=X[:, 1].min() - 1, stop=X[:, 1].max() + 1, step=0.01))
    plt.figure(figsize=(3,3))
    # 결정 경계 그리기
    grid = np.c_[X1.ravel(), X2.ravel()]
    try:       # tensorflow 모델: 한 번에 많이 예측해 빨리 그린다
        Z = classifier.predict(grid, batch_size=8192, verbose=0).reshape(X1.shape)
    except TypeError:   # sklearn 모델
        Z = classifier.predict(grid).reshape(X1.shape)
    plt.contourf(X1, X2, Z, alpha=0.3, cmap=ListedColormap(('red', 'green')))
    
    # 데이터 포인트 산점도
    colors = ('red', 'green')
    cmap = ListedColormap(colors)

    for idx, cl in enumerate(np.unique(y)):
        plt.scatter(x=X[y == cl, 0], y=X[y == cl, 1],
                    alpha=0.8, color=colors[idx],
                    label=cl)
    
    # 그래프 설정
    plt.title(title)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend(loc='upper left')
    plt.show()
