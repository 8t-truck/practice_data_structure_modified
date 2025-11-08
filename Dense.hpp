#pragma once
#include "Layer.hpp"
#include "Ops.hpp"
#include "Initializer.hpp"
// memset 함수 사용을 위해 cstring 헤더를 추가.
#include <cstring>

namespace vsnn {
	class Dense : public Layer {
	private:
		Matrix W_, b_;
		Matrix gW_, gb_;
	public:
		Dense(i32 in_dim, i32 out_dim, float init_scale = 0.01f)
			: W_(in_dim, out_dim), b_(1, out_dim), gW_(in_dim, out_dim), gb_(1, out_dim) {
			Initializer::Uniform(W_, init_scale, 123);
			b_.Fill(0.0f); gW_.Fill(0.0f); gb_.Fill(0.0f);
		}

		void Forward(const Matrix& X, Matrix& Y) override {
			Ops::MatMul(X, W_, Y);
			Ops::AddRowBias(Y, b_);
		}

		// 역전파 함수. 원본에 비해 대폭 최적화.
		void Backward(const Matrix& X, const Matrix& dY, Matrix& dX) override {
			const int N = X.Rows();    // 배치 크기
			const int K = W_.Rows();   // 입력 차원
			const int M = W_.Cols();   // 출력 차원

			// 1. 가중치 그래디언트 계산 (gW = X^T * dY) 
			if (gW_.Rows() != K || gW_.Cols() != M) gW_.Reset(K, M);

			// 업데이트: 포인터를 이용한 직접 메모리 접근
			const float* x_data = X.Data();
			const float* dy_data = dY.Data();
			float* gw_data = gW_.Data();

			//  업데이트: memset을 이용한 빠른 초기화
			// gW_ 행렬의 모든 원소를 0으로 빠르게 초기화한다. 루프를 사용하는 것보다 훨씬 빠르다.
			memset(gw_data, 0, K * M * sizeof(float));

			// 원본의 3중 루프 대신, 배치 내 각 데이터에 대해 outer product(외적)를 계산하여 누적하는 방식으로 변경.
			// 이는 메모리 접근 패턴을 개선하여 캐시 효율성을 높일 수 있다.
			for (int n = 0; n < N; ++n) {
				const float* x_row = x_data + n * K;
				const float* dy_row = dy_data + n * M;

				for (int k = 0; k < K; ++k) {
					const float x_val = x_row[k];
					float* gw_row = gw_data + k * M;

					// 업데이트: 루프 언롤링 
					// 가장 안쪽 연산을 8개씩 묶어 처리하여 성능을 향상시킨다.
					int m = 0;
					for (; m + 7 < M; m += 8) {
						gw_row[m] += x_val * dy_row[m];
						gw_row[m + 1] += x_val * dy_row[m + 1];
						gw_row[m + 2] += x_val * dy_row[m + 2];
						gw_row[m + 3] += x_val * dy_row[m + 3];
						gw_row[m + 4] += x_val * dy_row[m + 4];
						gw_row[m + 5] += x_val * dy_row[m + 5];
						gw_row[m + 6] += x_val * dy_row[m + 6];
						gw_row[m + 7] += x_val * dy_row[m + 7];
					}
					// 남은 원소들을 처리한다.
					for (; m < M; ++m) {
						gw_row[m] += x_val * dy_row[m];
					}
				}
			}

			// 2. 편향 그래디언트 계산 (gb = sum_rows(dY))
			if (gb_.Rows() != 1 || gb_.Cols() != M) gb_.Reset(1, M);
			float* gb_data = gb_.Data();
			// memset으로 빠르게 0으로 초기화한다.
			memset(gb_data, 0, M * sizeof(float));

			// dY의 모든 행을 순회하며 각 열의 합을 gb에 누적한다.
			for (int n = 0; n < N; ++n) {
				const float* dy_row = dy_data + n * M;
				// 업데이트: 루프 언롤링
				// 8개씩 묶어 처리한다.
				int m = 0;
				for (; m + 7 < M; m += 8) {
					gb_data[m] += dy_row[m];
					gb_data[m + 1] += dy_row[m + 1];
					gb_data[m + 2] += dy_row[m + 2];
					gb_data[m + 3] += dy_row[m + 3];
					gb_data[m + 4] += dy_row[m + 4];
					gb_data[m + 5] += dy_row[m + 5];
					gb_data[m + 6] += dy_row[m + 6];
					gb_data[m + 7] += dy_row[m + 7];
				}
				// 남은 원소들을 처리한다.
				for (; m < M; ++m) {
					gb_data[m] += dy_row[m];
				}
			}

			//  3. 입력 그래디언트 계산 (dX = dY * W^T) 
			if (dX.Rows() != N || dX.Cols() != K) dX.Reset(N, K);
			float* dx_data = dX.Data();
			const float* w_data = W_.Data();

			// dY의 각 행과 W의 각 행(W^T의 열)을 내적하여 dX의 각 원소를 계산한다.
			for (int n = 0; n < N; ++n) {
				const float* dy_row = dy_data + n * M;
				float* dx_row = dx_data + n * K;

				for (int k = 0; k < K; ++k) {
					float sum = 0.0f;
					const float* w_row = w_data + k * M;

					// 업데이트: 루프 언롤링 
					// 내적 계산 역시 8개씩 묶어 처리.
					int m = 0;
					for (; m + 7 < M; m += 8) {
						sum += dy_row[m] * w_row[m];
						sum += dy_row[m + 1] * w_row[m + 1];
						sum += dy_row[m + 2] * w_row[m + 2];
						sum += dy_row[m + 3] * w_row[m + 3];
						sum += dy_row[m + 4] * w_row[m + 4];
						sum += dy_row[m + 5] * w_row[m + 5];
						sum += dy_row[m + 6] * w_row[m + 6];
						sum += dy_row[m + 7] * w_row[m + 7];
					}
					// 남은 원소들을 처리.
					for (; m < M; ++m) {
						sum += dy_row[m] * w_row[m];
					}

					dx_row[k] = sum;
				}
			}
		}

		void ZeroGrad() override { gW_.Fill(0.0f); gb_.Fill(0.0f); }
		void Step(float) override {}

		// 접근자 함수들은 원본과 동일.
		Matrix& WRef() { return W_; }
		Matrix& bRef() { return b_; }
		Matrix& gWRef() { return gW_; }
		Matrix& gbRef() { return gb_; }
		const Matrix& W() const { return W_; }
		const Matrix& b() const { return b_; }
		const Matrix& gW() const { return gW_; }
		const Matrix& gb() const { return gb_; }
	};
}