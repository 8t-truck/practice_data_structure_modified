#pragma once
#include <cmath>
#include <algorithm>
#include <vector>
#include <deque>
#include <cstring>
#include "Matrix.hpp"

using namespace std;

namespace vsnn {
	class Ops {
	public:
		// 행렬 곱셈 (Y = X * W) 함수.
		static void MatMul(const Matrix& X, const Matrix& W, Matrix& Y) {
			const int N = X.Rows();
			const int K = X.Cols();
			const int M = W.Cols();

			if (Y.Rows() != N || Y.Cols() != M) Y.Reset(N, M);

			// 업데이트: 포인터를 이용한 직접 메모리 접근 
			// 원본의 X(n, k) 방식 대신 Data() 포인터를 직접 사용하여 중간 과정 없이 메모리에 바로 접근한다.
			// 이는 함수 호출 오버헤드를 줄여 성능을 향상시킨다.
			const float* x_data = X.Data();
			const float* w_data = W.Data();
			float* y_data = Y.Data();

			for (int n = 0; n < N; ++n) {
				const float* x_row = x_data + n * K;
				float* y_row = y_data + n * M;

				for (int m = 0; m < M; ++m) {
					float sum = 0.0f;
					const float* w_col = w_data + m;

					// 업데이트: 루프 언롤링 (Loop Unrolling) 
					// 가장 안쪽 루프에서 8개의 연산을 한 번에 처리하도록 코드를 펼쳤다.
					// 루프 반복에 드는 비용을 줄이고 CPU의 파이프라이닝 효율을 높여 계산 속도를 크게 개선한다.
					int k = 0;
					for (; k + 7 < K; k += 8) {
						// W 행렬은 행 우선 저장 방식이므로, 열을 순회하려면 k * M 만큼 건너뛰어야 한다.
						sum += x_row[k] * w_col[k * M];
						sum += x_row[k + 1] * w_col[(k + 1) * M];
						sum += x_row[k + 2] * w_col[(k + 2) * M];
						sum += x_row[k + 3] * w_col[(k + 3) * M];
						sum += x_row[k + 4] * w_col[(k + 4) * M];
						sum += x_row[k + 5] * w_col[(k + 5) * M];
						sum += x_row[k + 6] * w_col[(k + 6) * M];
						sum += x_row[k + 7] * w_col[(k + 7) * M];
					}

					// 8개씩 처리하고 남은 나머지 원소들을 계산한다.
					for (; k < K; ++k) {
						sum += x_row[k] * w_col[k * M];
					}

					y_row[m] = sum;
				}
			}
		}

		// 행렬의 모든 행에 편향(bias) 벡터를 더하는 함수.
		static void AddRowBias(Matrix& Y, const Matrix& b) {
			const int N = Y.Rows();
			const int M = Y.Cols();
			// 업데이트: 포인터를 이용한 직접 메모리 접근 
			float* y_data = Y.Data();
			const float* b_data = b.Data();

			for (int n = 0; n < N; ++n) {
				float* y_row = y_data + n * M;
				// 업데이트: 루프 언롤링 (Loop Unrolling) 
				// 덧셈 연산 역시 8개씩 묶어 처리하여 성능을 향상시킨다.
				int m = 0;
				for (; m + 7 < M; m += 8) {
					y_row[m] += b_data[m];
					y_row[m + 1] += b_data[m + 1];
					y_row[m + 2] += b_data[m + 2];
					y_row[m + 3] += b_data[m + 3];
					y_row[m + 4] += b_data[m + 4];
					y_row[m + 5] += b_data[m + 5];
					y_row[m + 6] += b_data[m + 6];
					y_row[m + 7] += b_data[m + 7];
				}
				// 남은 원소들을 처리한다.
				for (; m < M; ++m) {
					y_row[m] += b_data[m];
				}
			}
		}

		// ReLU 활성화 함수 (Forward).
		static void ReLUForward(const Matrix& X, Matrix& Y) {
			const int N = X.Rows();
			const int M = X.Cols();
			if (Y.Rows() != N || Y.Cols() != M) Y.Reset(N, M);

			const float* x_data = X.Data();
			float* y_data = Y.Data();
			const size_t total = N * M;

			// 업데이트: 루프 언롤링 (Loop Unrolling)
			// 행렬 전체를 1차원 배열로 보고, 16개 원소씩 한 번에 처리하여 속도를 높인다.
			size_t i = 0;
			for (; i + 15 < total; i += 16) {
				y_data[i] = (x_data[i] > 0.0f) ? x_data[i] : 0.0f;
				y_data[i + 1] = (x_data[i + 1] > 0.0f) ? x_data[i + 1] : 0.0f;
				y_data[i + 2] = (x_data[i + 2] > 0.0f) ? x_data[i + 2] : 0.0f;
				y_data[i + 3] = (x_data[i + 3] > 0.0f) ? x_data[i + 3] : 0.0f;
				y_data[i + 4] = (x_data[i + 4] > 0.0f) ? x_data[i + 4] : 0.0f;
				y_data[i + 5] = (x_data[i + 5] > 0.0f) ? x_data[i + 5] : 0.0f;
				y_data[i + 6] = (x_data[i + 6] > 0.0f) ? x_data[i + 6] : 0.0f;
				y_data[i + 7] = (x_data[i + 7] > 0.0f) ? x_data[i + 7] : 0.0f;
				y_data[i + 8] = (x_data[i + 8] > 0.0f) ? x_data[i + 8] : 0.0f;
				y_data[i + 9] = (x_data[i + 9] > 0.0f) ? x_data[i + 9] : 0.0f;
				y_data[i + 10] = (x_data[i + 10] > 0.0f) ? x_data[i + 10] : 0.0f;
				y_data[i + 11] = (x_data[i + 11] > 0.0f) ? x_data[i + 11] : 0.0f;
				y_data[i + 12] = (x_data[i + 12] > 0.0f) ? x_data[i + 12] : 0.0f;
				y_data[i + 13] = (x_data[i + 13] > 0.0f) ? x_data[i + 13] : 0.0f;
				y_data[i + 14] = (x_data[i + 14] > 0.0f) ? x_data[i + 14] : 0.0f;
				y_data[i + 15] = (x_data[i + 15] > 0.0f) ? x_data[i + 15] : 0.0f;
			}

			// 남은 원소들을 처리한다.
			for (; i < total; ++i) {
				y_data[i] = (x_data[i] > 0.0f) ? x_data[i] : 0.0f;
			}
		}

		// ReLU 활성화 함수 (Backward).
		static void ReLUBackward(const Matrix& X, const Matrix& dY, Matrix& dX) {
			const int N = X.Rows();
			const int M = X.Cols();
			if (dX.Rows() != N || dX.Cols() != M) dX.Reset(N, M);

			const float* x_data = X.Data();
			const float* dy_data = dY.Data();
			float* dx_data = dX.Data();
			const size_t total = N * M;

			// === 업데이트: 루프 언롤링 (Loop Unrolling) ===
			// Forward와 마찬가지로 16개 원소씩 한 번에 처리한다.
			size_t i = 0;
			for (; i + 15 < total; i += 16) {
				dx_data[i] = (x_data[i] > 0.0f) ? dy_data[i] : 0.0f;
				dx_data[i + 1] = (x_data[i + 1] > 0.0f) ? dy_data[i + 1] : 0.0f;
				dx_data[i + 2] = (x_data[i + 2] > 0.0f) ? dy_data[i + 2] : 0.0f;
				dx_data[i + 3] = (x_data[i + 3] > 0.0f) ? dy_data[i + 3] : 0.0f;
				dx_data[i + 4] = (x_data[i + 4] > 0.0f) ? dy_data[i + 4] : 0.0f;
				dx_data[i + 5] = (x_data[i + 5] > 0.0f) ? dy_data[i + 5] : 0.0f;
				dx_data[i + 6] = (x_data[i + 6] > 0.0f) ? dy_data[i + 6] : 0.0f;
				dx_data[i + 7] = (x_data[i + 7] > 0.0f) ? dy_data[i + 7] : 0.0f;
				dx_data[i + 8] = (x_data[i + 8] > 0.0f) ? dy_data[i + 8] : 0.0f;
				dx_data[i + 9] = (x_data[i + 9] > 0.0f) ? dy_data[i + 9] : 0.0f;
				dx_data[i + 10] = (x_data[i + 10] > 0.0f) ? dy_data[i + 10] : 0.0f;
				dx_data[i + 11] = (x_data[i + 11] > 0.0f) ? dy_data[i + 11] : 0.0f;
				dx_data[i + 12] = (x_data[i + 12] > 0.0f) ? dy_data[i + 12] : 0.0f;
				dx_data[i + 13] = (x_data[i + 13] > 0.0f) ? dy_data[i + 13] : 0.0f;
				dx_data[i + 14] = (x_data[i + 14] > 0.0f) ? dy_data[i + 14] : 0.0f;
				dx_data[i + 15] = (x_data[i + 15] > 0.0f) ? dy_data[i + 15] : 0.0f;
			}

			// 남은 원소들을 처리한다.
			for (; i < total; ++i) {
				dx_data[i] = (x_data[i] > 0.0f) ? dy_data[i] : 0.0f;
			}
		}

		// Softmax 함수 (단일 행에 대해).
		static void SoftmaxRow(const float* logits, float* probs, int C) {
			// 최댓값을 찾는 부분은 원본과 기능적으로 동일하다.
			float m = logits[0];
			for (int i = 1; i < C; ++i) {
				if (logits[i] > m) m = logits[i];
			}

			float s = 0.0f;
			for (int i = 0; i < C; ++i) {
				probs[i] = exp(logits[i] - m);
				s += probs[i];
			}

			if (s == 0.0f) s = 1e-12f;
			// 업데이트: 나누기를 곱셈으로 변경 
			// 원본에서는 루프 안에서 C번의 나누기(probs[i] /= s)를 수행했다.
			// 수정된 코드에서는 합계(s)의 역수를 한 번만 계산하고, 루프 안에서는 곱셈을 C번 수행한다.
			// 대부분의 CPU 아키텍처에서 부동소수점 곱셈이 나눗셈보다 빠르므로 이 방식이 더 효율적이다.
			const float inv_s = 1.0f / s;
			for (int i = 0; i < C; ++i) {
				probs[i] *= inv_s;
			}
		}
	};
}