#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <random>
#include <iomanip>
#include <algorithm>
#include <array>
#include <numeric>
// stack 헤더 추가: OptimizedTrainUpdater에서 레이어 관리를 위해 스택 자료구조를 사용한다.
#include <stack>
// cstring 헤더 추가: 빠른 메모리 복사를 위해 memcpy 함수를 사용하기 위함.
#include <cstring>

#include "Matrix.hpp"
#include "Dense.hpp"
#include "Activations.hpp"
#include "Loss.hpp"
#include "Sequential.hpp"
#include "Perceptron.hpp"
#include "Timer.hpp"
// 원본에 있던 Trainer.hpp, Ops.hpp 등의 헤더는 아래에 클래스를 직접 구현했으므로 제거.

using namespace vsnn;
using namespace std;

// 새로운 클래스: OptimizedTrainUpdater
// 신경망의 가중치(weights)와 편향(biases)을 더 빠르게 업데이트하기 위해 특별히 설계된 클래스다.
class OptimizedTrainUpdater {
private:
	// static 멤버 변수: 프로그램 전체에서 단 하나만 존재한다.
	// 모델의 Dense 레이어들을 저장할 스택이다. 역전파 순서대로 처리하기 용이하다.
	static stack<Dense*> layer_stack_;
	// 초기화 여부를 확인하는 플래그다. 레이어 스택을 한 번만 채우기 위해 사용된다.
	static bool initialized_;

public:
	// 모델의 파라미터를 업데이트하는 핵심 함수다.
	static void Update(Sequential& model, float lr) {
		// initialized_ 플래그를 확인하여 레이어 스택이 비어있으면 딱 한 번만 실행한다.
		if (!initialized_) {
			// 모델의 모든 레이어를 순회한다.
			for (size_t i = 0; i < model.NumLayers(); ++i) {
				// dynamic_cast를 사용해 해당 레이어가 가중치를 가진 Dense 레이어인지 확인한다.
				Dense* D = dynamic_cast<Dense*>(model.LayerAt(i));
				// Dense 레이어가 맞다면 스택에 추가한다.
				if (D) layer_stack_.push(D);
			}
			// 초기화가 완료되었음을 표시한다.
			initialized_ = true;
		}

		// 실제 업데이트를 위해 원본 스택을 복사한다. 원본은 계속 유지된다.
		stack<Dense*> temp_stack = layer_stack_;

		// 스택이 빌 때까지 레이어를 하나씩 꺼내어 파라미터를 업데이트한다.
		while (!temp_stack.empty()) {
			Dense* D = temp_stack.top();
			temp_stack.pop();

			// 가중치(W), 가중치 그래디언트(gW), 편향(b), 편향 그래디언트(gb)에 대한 참조를 얻는다.
			// 참조(&)를 사용하면 큰 데이터를 복사하지 않아 효율적이다.
			Matrix& W = D->WRef();
			Matrix& gW = D->gWRef();
			Matrix& b = D->bRef();
			Matrix& gb = D->gbRef();

			// 가중치 행렬 데이터의 시작 주소를 포인터로 가져온다.
			float* w = W.Data();
			const float* gw = gW.Data();
			const size_t w_size = W.Raw().size(); // 전체 가중치의 개수

			// === 루프 언롤링 (Loop Unrolling) 최적화 부분 ===
			// 기존에는 for 루프에서 가중치를 하나씩 업데이트했지만, 여기서는 32개씩 묶어서 처리한다.
			// 루프 자체의 부하를 줄이고, CPU가 데이터를 효율적으로 처리하도록 도와 성능을 크게 향상시킨다.
			size_t i = 0;
			for (; i + 31 < w_size; i += 32) {
				w[i] -= lr * gw[i];
				w[i + 1] -= lr * gw[i + 1];
				w[i + 2] -= lr * gw[i + 2];
				w[i + 3] -= lr * gw[i + 3];
				w[i + 4] -= lr * gw[i + 4];
				w[i + 5] -= lr * gw[i + 5];
				w[i + 6] -= lr * gw[i + 6];
				w[i + 7] -= lr * gw[i + 7];
				w[i + 8] -= lr * gw[i + 8];
				w[i + 9] -= lr * gw[i + 9];
				w[i + 10] -= lr * gw[i + 10];
				w[i + 11] -= lr * gw[i + 11];
				w[i + 12] -= lr * gw[i + 12];
				w[i + 13] -= lr * gw[i + 13];
				w[i + 14] -= lr * gw[i + 14];
				w[i + 15] -= lr * gw[i + 15];
				w[i + 16] -= lr * gw[i + 16];
				w[i + 17] -= lr * gw[i + 17];
				w[i + 18] -= lr * gw[i + 18];
				w[i + 19] -= lr * gw[i + 19];
				w[i + 20] -= lr * gw[i + 20];
				w[i + 21] -= lr * gw[i + 21];
				w[i + 22] -= lr * gw[i + 22];
				w[i + 23] -= lr * gw[i + 23];
				w[i + 24] -= lr * gw[i + 24];
				w[i + 25] -= lr * gw[i + 25];
				w[i + 26] -= lr * gw[i + 26];
				w[i + 27] -= lr * gw[i + 27];
				w[i + 28] -= lr * gw[i + 28];
				w[i + 29] -= lr * gw[i + 29];
				w[i + 30] -= lr * gw[i + 30];
				w[i + 31] -= lr * gw[i + 31];
			}

			// 32개씩 처리하고 남은 나머지 가중치들을 처리하는 루프다.
			for (; i < w_size; ++i) {
				w[i] -= lr * gw[i];
			}

			// 편향(bias)을 업데이트한다. 편향은 개수가 많지 않아 간단한 루프로 처리해도 충분하다.
			const int b_cols = b.Cols();
			for (int j = 0; j < b_cols; ++j) {
				b(0, j) -= lr * gb(0, j);
			}
		}
	}
};

// static 멤버 변수 초기화
stack<Dense*> OptimizedTrainUpdater::layer_stack_;
bool OptimizedTrainUpdater::initialized_ = false;

// 학습 설정을 담는 구조체다. 원본의 Trainer.hpp에 있던 것을 가져왔다.
struct TrainConfig {
	int epochs = 50;
	int batch = 64;
	float lr = 1e-2f;
	int warmup = 1;
	int repeats = 3;
	unsigned seed = 0;
};

// 학습 결과를 담는 구조체다. 원본의 Trainer.hpp에 있던 것을 가져왔다.
struct TrainReport {
	double median_ms_per_epoch = 0.0;
	double median_update_ms_per_epoch = 0.0;
	float last_loss = 0.0f;
};

// 모델 학습을 총괄하는 Trainer 클래스다. 원본의 Trainer.hpp 내용을 가져와 일부 수정했다.
class Trainer {
private:
	// 전체 데이터(X, y)에서 현재 배치에 해당하는 부분(Xb, yb)만 잘라내는 함수다.
	static void SliceBatch(const Matrix& X, const vector<int>& y, int beg, int end, Matrix& Xb, vector<int>& yb) {
		const int N = end - beg;
		const int D = X.Cols();
		if (Xb.Rows() != N || Xb.Cols() != D) Xb.Reset(N, D);
		yb.resize(N);

		const float* x_data = X.Data();
		float* xb_data = Xb.Data();

		// === memcpy 최적화 부분 ===
		// 원본에서는 for 루프로 원소를 하나씩 복사했지만, memcpy를 사용하면 훨씬 빠르다.
		// (beg + i) 위치에서 시작하는 D개의 float 데이터를 한 번에 복사한다.
		for (int i = 0; i < N; ++i) {
			memcpy(xb_data + i * D, x_data + (beg + i) * D, D * sizeof(float));
			yb[i] = y[beg + i];
		}
	}

public:
	// 템플릿을 사용하여 어떤 Updater를 쓸지 지정할 수 있다. 기본값은 우리가 만든 OptimizedTrainUpdater다.
	template<typename Updater = OptimizedTrainUpdater>
	static TrainReport Train(Sequential& model, const Matrix& X, const vector<int>& y, const TrainConfig& cfg) {
		SoftmaxCrossEntropy CE;
		Matrix logits, dlogits;
		Timer T, TU;
		mt19937 rng(cfg.seed);

		vector<double> epoch_ms_list, update_ms_list;
		float last_loss = 0.0f;

		for (int r = 0; r < cfg.repeats; ++r) {
			vector<int> idx(X.Rows());
			iota(idx.begin(), idx.end(), 0);
			shuffle(idx.begin(), idx.end(), rng);

			// 데이터를 섞기 위해 새로운 행렬과 벡터를 준비한다.
			Matrix Xs(X.Rows(), X.Cols());
			vector<int> ys = y;

			const float* x_data = X.Data();
			float* xs_data = Xs.Data();
			const int D = X.Cols();
			const int N = X.Rows();

			// === memcpy 최적화 부분 ===
			// 섞인 인덱스(idx)에 따라 원본 데이터(X, y)를 재배치하여 섞인 데이터셋(Xs, ys)을 만든다.
			// 여기서도 memcpy를 사용하여 데이터 복사 속도를 높인다.
			for (int i = 0; i < N; ++i) {
				memcpy(xs_data + i * D, x_data + idx[i] * D, D * sizeof(float));
				ys[i] = y[idx[i]];
			}

			double sum_epoch_ms = 0.0;
			double sum_up_ms = 0.0;

			// 에포크(epoch)만큼 학습을 반복한다.
			for (int e = 0; e < cfg.epochs; ++e) {
				T.Tic();

				// 미니배치 단위로 학습을 진행한다.
				for (int beg = 0; beg < N; beg += cfg.batch) {
					const int end = min(N, beg + cfg.batch);
					Matrix Xb;
					vector<int> yb;
					SliceBatch(Xs, ys, beg, end, Xb, yb);

					model.Forward(Xb, logits);      // 순전파
					last_loss = CE.Forward(logits, yb);
					CE.Backward(yb, dlogits);     // 역전파 (손실 함수)
					model.ZeroGrad();               // 그래디언트 초기화
					model.Backward(dlogits);      // 역전파 (모델)

					TU.Tic();
					// 지정된 Updater(OptimizedTrainUpdater)를 호출하여 파라미터를 업데이트한다.
					Updater::Update(model, cfg.lr);
					double up_ms = TU.TocMs();
					sum_up_ms += up_ms;
				}

				double ep_ms = T.TocMs();
				if (e >= cfg.warmup) sum_epoch_ms += ep_ms;
			}

			int eff_epochs = max(0, cfg.epochs - cfg.warmup);
			double avg_ep_ms = (eff_epochs > 0) ? (sum_epoch_ms / eff_epochs) : 0.0;
			double avg_up_ms = (eff_epochs > 0) ? (sum_up_ms / eff_epochs) : 0.0;

			epoch_ms_list.push_back(avg_ep_ms);
			update_ms_list.push_back(avg_up_ms);
		}

		auto median_of = [](vector<double>& v) {
			sort(v.begin(), v.end());
			return v[v.size() / 2];
			};

		return TrainReport{ median_of(epoch_ms_list), median_of(update_ms_list), last_loss };
	}
};

// 아래부터는 데이터 로딩 및 전처리, 메인 실행 로직이다.
// 원본 코드와 거의 동일하지만, 일부 함수에서 memcpy 최적화가 적용되었다.

static bool LoadCovertypeCSV(const std::string& path, Matrix& X, vector<int>& y,
	int max_rows = -1, int stride = 1) {
	std::ifstream fin(path);
	if (!fin.is_open()) return false;
	std::string line; int row = 0; int kept = 0;

	std::vector<std::array<float, 54>> feats; feats.reserve(10000);
	std::vector<int> labels; labels.reserve(10000);

	while (std::getline(fin, line)) {
		if (line.empty()) continue;
		if ((row++ % stride) != 0) continue;
		std::stringstream ss(line);
		std::string tok; std::array<float, 54> f{};
		int col = 0; bool ok = true; float v = 0.f;
		for (; col < 54; ++col) {
			if (!std::getline(ss, tok, ',')) { ok = false; break; }
			try { v = std::stof(tok); }
			catch (...) { ok = false; break; }
			f[col] = v;
		}
		if (!ok) continue;
		if (!std::getline(ss, tok, ',')) continue;
		int lab = 0; try { lab = std::stoi(tok); }
		catch (...) { continue; }
		if (lab < 1 || lab > 7) continue;
		labels.push_back(lab - 1);
		feats.push_back(f);
		++kept;
		if (max_rows > 0 && kept >= max_rows) break;
	}

	const int N = static_cast<int>(feats.size());
	if (N == 0) return false;
	X.Reset(N, 54); y = labels;
	for (int n = 0; n < N; ++n) for (int d = 0; d < 54; ++d) X(n, d) = feats[n][d];

	return true;
}

static void StandardizeCovertype(Matrix& X) {
	const int N = X.Rows();
	const int cont = 10;
	vector<float> mean(cont, 0.f), stdv(cont, 0.f);
	for (int d = 0; d < cont; ++d) {
		for (int n = 0; n < N; ++n) mean[d] += X(n, d);
		mean[d] /= std::max(1, N);
		for (int n = 0; n < N; ++n) { float z = X(n, d) - mean[d]; stdv[d] += z * z; }
		stdv[d] = std::sqrt(stdv[d] / std::max(1, N));
		if (stdv[d] == 0.f) stdv[d] = 1.f;
		for (int n = 0; n < N; ++n) X(n, d) = (X(n, d) - mean[d]) / stdv[d];
	}
}

// 특정 인덱스(idx)에 해당하는 행들을 모아서 새로운 행렬(Xo, yo)을 만드는 함수다.
static void GatherRows(const Matrix& X, const vector<int>& y, const vector<int>& idx, Matrix& Xo, vector<int>& yo) {
	const int N = (int)idx.size(), D = X.Cols();
	Xo.Reset(N, D); yo.resize(N);

	const float* x_data = X.Data();
	float* xo_data = Xo.Data();

	// === memcpy 최적화 부분 ===
	// 원본에서는 이중 for문으로 원소 하나하나를 복사한다. (for (int d=0...))
	// 수정된 코드에서는 memcpy를 이용해 각 행(row) 전체를 한 번에 복사하여 속도를 높인다.
	for (int i = 0; i < N; ++i) {
		int n = idx[i];
		memcpy(xo_data + i * D, x_data + n * D, D * sizeof(float));
		yo[i] = y[n];
	}
}

static int ArgMaxRow0(const Matrix& logits) {
	int C = logits.Cols(); int bi = 0; float bv = logits(0, 0);
	for (int j = 1; j < C; ++j) { if (logits(0, j) > bv) { bv = logits(0, j); bi = j; } }
	return bi;
}

int main() {
	// 데이터 준비 (이 부분은 원본과 동일)
	Matrix X; vector<int> y;
	const string path = "covtype.data";
	const int max_rows = 120000;
	const int stride = 2;

	if (!LoadCovertypeCSV(path, X, y, max_rows, stride)) {
		cerr << "[ERROR] " << path << " load failed." << endl;
		return 1;
	}
	StandardizeCovertype(X);

	// 데이터셋 분리 (훈련/테스트) (이 부분은 원본과 동일)
	const int N = X.Rows();
	vector<int> idx(N);
	iota(idx.begin(), idx.end(), 0);
	mt19937 rng(0);
	shuffle(idx.begin(), idx.end(), rng);
	const int Ntrain = (int)(N * 0.9);
	vector<int> idx_tr(idx.begin(), idx.begin() + Ntrain);
	vector<int> idx_te(idx.begin() + Ntrain, idx.end());
	Matrix Xtr, Xte;
	vector<int> ytr, yte;
	GatherRows(X, y, idx_tr, Xtr, ytr);
	GatherRows(X, y, idx_te, Xte, yte);

	cout << "[Dataset] rows=" << N << " (train=" << Xtr.Rows() << ", test=" << Xte.Rows() << ") D=54 C=7" << endl;

	// 모델 구성 (이 부분은 원본과 동일)
	Sequential model;
	model.Add<Dense>(54, 256);
	model.Add<ReLU>();
	model.Add<Dense>(256, 7);

	// 학습 전 추론 (이 부분은 원본과 동일)
	cout << "[Inference-only before training]" << endl;
	cout << "five examples" << endl;
	for (int n = 0; n < min(5, (int)yte.size()); ++n) {
		Matrix X1(1, Xte.Cols());
		for (int d = 0; d < Xte.Cols(); ++d) X1(0, d) = Xte(n, d);
		Matrix logits;
		model.Forward(X1, logits);
		int pred = ArgMaxRow0(logits);
		SoftmaxCrossEntropy CE1;
		vector<int> y1(1, yte[n]);
		float loss1 = CE1.Forward(logits, y1);
		cout << "\n" << endl;
		cout << fixed << setprecision(4)
			<< " sample index:" << n
			<< " pred=" << pred
			<< " answer=" << yte[n]
			<< " loss=" << loss1 << "";
	}

	Timer TotalTimer;
	TotalTimer.Tic();

	// 학습 설정 (이 부분은 원본과 동일)
	TrainConfig cfg;
	cfg.epochs = 1;
	cfg.batch = 1024;
	cfg.lr = 5e-2f;
	cfg.warmup = 1;
	cfg.repeats = 3;

	// === 학습 실행 부분의 변경점 ===
	// 원본에서는 TrainUpdater를 사용했지만, 여기서는 새로 만든 OptimizedTrainUpdater를 명시적으로 사용한다.
	// 이를 통해 우리가 구현한 빠른 업데이트 로직이 학습에 사용된다.
	auto report = Trainer::Train<OptimizedTrainUpdater>(model, X, y, cfg);
	double total_ms = TotalTimer.TocMs();

	cout << "\n" << endl;
	cout << "[Training report]" << endl;
	cout << " total training time (ms): " << total_ms << "\n";
	cout << " final loss : " << report.last_loss << "";

	// 학습 후 추론 (이 부분은 원본과 동일)
	cout << "\n" << endl;
	cout << "[Inference - only after training]" << endl;
	cout << "five examples" << endl;
	for (int n = 0; n < min(5, (int)yte.size()); ++n) {
		Matrix X1(1, Xte.Cols());
		for (int d = 0; d < Xte.Cols(); ++d) X1(0, d) = Xte(n, d);
		Matrix logits;
		model.Forward(X1, logits);
		int pred = ArgMaxRow0(logits);
		SoftmaxCrossEntropy CE1;
		vector<int> y1(1, yte[n]);
		float loss1 = CE1.Forward(logits, y1);
		cout << "\n" << endl;
		cout << fixed << setprecision(4)
			<< " sample index:" << n
			<< " pred=" << pred
			<< " answer=" << yte[n]
			<< " loss=" << loss1 << "";
	}

	// 테스트 정확도 확인 (이 부분은 원본과 동일)
	int correct = 0;
	Matrix logits;
	for (int n = 0; n < Xte.Rows(); ++n) {
		Matrix X1(1, Xte.Cols());
		for (int d = 0; d < Xte.Cols(); ++d) X1(0, d) = Xte(n, d);
		model.Forward(X1, logits);
		if (ArgMaxRow0(logits) == yte[n]) ++correct;
	}
	double acc = (double)correct / max(1, Xte.Rows());
	cout << "\n" << endl;
	cout << "[Test accuracy] " << fixed << setprecision(4) << acc << endl;

	return 0;
}