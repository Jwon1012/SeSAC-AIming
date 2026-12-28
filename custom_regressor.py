import numpy as np


def polynomial_features(X, degree):
    n = X.shape[0]
    features = [np.ones(n)]
    for d in range(1, degree + 1):
        features.append(np.power(X, d))
    return np.column_stack(features)

def polynomial_regression_gradient_descent(X, y, lr=0.01, degree=2, iterations=1000):
    # 다항 특징 생성
    X_poly = polynomial_features(X, degree)

    m, n = X_poly.shape

    # 가중치 초기화
    W = np.zeros(n)
    b = 0

    # 반복을 통한 경사 하강 실행
    for _ in range(iterations):
        # 현재 예측
        y_pred = np.dot(X_poly, W) + b

        # 손실 함수의 기울기 계산
        dW = -(2/m) * np.dot(X_poly.T, (y - y_pred))
        db = -(2/m) * np.sum(y - y_pred)

        # 가중치 업데이트
        W -= lr * dW
        b -= lr * db

    return W, b

def ridge_regression_gradient_descent(X, y, lr=0.01, alpha=1.0, iterations=1000):
    m, n = X.shape

    # 가중치 초기화
    W = np.zeros(n)
    b = 0

    # 반복을 통한 경사 하강 실행
    for _ in range(iterations):
        # 현재 예측
        y_pred = np.dot(X, W) + b

        # 손실 함수의 기울기 계산 (L2 정규화 추가)
        dW = -(2/m) * np.dot(X.T, (y - y_pred)) + 2 * alpha * W
        db = -(2/m) * np.sum(y - y_pred)

        # 가중치 업데이트
        W -= lr * dW
        b -= lr * db

    return W, b


def lasso_gradient_descent(X, y, lr=0.01, alpha=0.1, iterations=1000):
    # 데이터의 행과 열의 수
    m, n = X.shape

    # 가중치 초기화
    W = np.zeros(n)
    b = 0

    # 반복을 통한 경사 하강 실행
    for _ in range(iterations):
        # 현재 예측
        y_pred = np.dot(X, W) + b

        # 손실 함수의 기울기 계산
        dW = -(2/m) * np.dot(X.T, (y - y_pred)) + alpha * np.sign(W)
        db = -(2/m) * np.sum(y - y_pred)

        # 가중치 업데이트
        W -= lr * dW
        b -= lr * db

    return W, b