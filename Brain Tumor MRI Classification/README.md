# Brain Tumor MRI Classification

**PyTorch로 구현한 14층 CNN 기반 뇌 MRI 4종 분류 프로젝트**

뇌 MRI 이미지를 `glioma_tumor`, `meningioma_tumor`, `no_tumor`, `pituitary_tumor`로 분류합니다. 컴퓨터비전 수업 과제로 진행했으며, 데이터 준비부터 모델 학습, 최적 체크포인트 선택, 테스트 평가까지 하나의 노트북에 구현했습니다.

**[노트북 보기](Brain_Tumor_MRI_Classification.ipynb)** · Python · PyTorch · Google Colab

## 주요 구현

- `CustomDataset`과 `DataLoader`를 이용한 이미지·라벨 로딩 및 배치 처리
- 클래스 비율을 유지하는 학습·검증 분할과 학습 데이터 기준 정규화
- 학습 이미지에만 적용하는 6종의 데이터 증강
- Convolution 12개와 Fully Connected 2개로 구성한 CNN
- 검증 손실 기반 학습률 조절·조기 종료, 검증 정확도 기반 체크포인트 선택
- 클래스별 평가 지표, 혼동행렬, 학습 곡선, 오분류 이미지 분석

## 실행 방법

### 1. 노트북 열기

`Brain_Tumor_MRI_Classification.ipynb`를 Google Colab에서 열고 GPU 런타임을 선택합니다. 코드에서 CUDA 사용 가능 여부를 확인하며, CUDA가 없으면 CPU를 사용합니다.

필요한 주요 패키지는 다음과 같습니다. 패키지가 없는 환경에서는 노트북 셀에서 설치합니다.

```python
%pip install torch torchvision numpy pandas matplotlib pillow scikit-learn ipython
```

### 2. 데이터 준비

수업에서 제공된 뇌 MRI 데이터셋을 별도로 준비합니다. 데이터 다운로드 기능은 노트북에 포함되어 있지 않습니다.

데이터 루트 아래에 `Training`과 `Testing` 폴더가 있어야 하며, 각 폴더에는 아래 네 클래스 폴더가 필요합니다. 지원하는 이미지 확장자는 `.jpg`, `.jpeg`, `.png`입니다.

| 구분 | 필요한 폴더 |
|---|---|
| 학습 원본 | `Training/glioma_tumor`, `Training/meningioma_tumor`, `Training/no_tumor`, `Training/pituitary_tumor` |
| 최종 테스트 | `Testing/glioma_tumor`, `Testing/meningioma_tumor`, `Testing/no_tumor`, `Testing/pituitary_tumor` |

### 3. 경로 설정 후 전체 실행

첫 번째 코드 셀의 `DATA_SOURCE`를 실제 데이터 위치로 변경합니다. 아래 예시 중 한 가지 방식을 사용합니다.

**Google Drive의 폴더를 사용하는 경우**

```python
DATA_SOURCE = "/content/drive/MyDrive/BrainMRI"
OUTPUT_ROOT = "/content/drive/MyDrive/BrainMRI_results"
```

`BrainMRI`는 `Training`과 `Testing`을 포함하는 상위 폴더입니다. Drive 경로를 사용하면 노트북에서 Drive 마운트를 요청합니다.

**Colab에 ZIP 파일을 업로드한 경우**

```python
DATA_SOURCE = "/content/archive (4).zip"
OUTPUT_ROOT = "/content/mri_results"
```

ZIP 안에는 `Training`과 `Testing`을 함께 포함하는 데이터 루트가 하나 있어야 합니다. 압축은 자동으로 해제됩니다.

설정 후 모든 셀을 위에서부터 실행합니다. 전체 실행에는 모델 학습이 포함됩니다. 완료되면 마지막 셀에 결과 폴더가 출력됩니다. Colab 임시 저장소를 사용했다면 런타임 종료 전에 결과를 내려받아야 합니다.

## 데이터 구성

원본 `Training`의 15%를 검증 데이터로 분리합니다. `train_test_split`의 `stratify`를 사용해 클래스 비율을 유지하며, 기존 `Testing`은 최종 평가에 사용합니다.

| 클래스 | 원본 Training | 학습 | 검증 | 테스트 |
|---|---:|---:|---:|---:|
| Glioma | 826 | 702 | 124 | 100 |
| Meningioma | 822 | 698 | 124 | 115 |
| No tumor | 395 | 336 | 59 | 105 |
| Pituitary tumor | 827 | 703 | 124 | 74 |
| **합계** | **2,870** | **2,439** | **431** | **394** |

학습 원본은 `no_tumor`가 다른 클래스보다 적은 불균형 데이터입니다. 평가에서는 전체 정확도와 함께 클래스별 지표 및 macro 평균을 확인합니다.

### 전처리와 증강

이미지를 RGB 3채널로 변환하고 128×128로 리사이즈합니다. 픽셀을 `[0, 1]`로 스케일링한 뒤, 증강하지 않은 학습 분할에서 계산한 채널별 평균과 표준편차로 정규화합니다. 같은 정규화 통계를 검증·테스트에도 적용합니다.

다음 증강은 학습 데이터에만 적용합니다.

| 기법 | 설정 |
|---|---|
| 좌우반전 | 확률 0.5 |
| 회전 | ±15° |
| 이동 | 가로·세로 크기의 최대 10% |
| 확대·축소 | 0.9~1.1배 |
| 밝기 조절 | ±10% 또는 ±15% |
| 대비 조절 | ±10% 또는 ±15% |

밝기·대비 강도가 다른 두 후보를 동일한 초기 가중치와 데이터 순서로 각각 1 epoch 학습합니다. 검증 정확도가 높은 후보를 선택하고, 동률이면 검증 손실이 낮은 후보, 이후 강도가 낮은 후보를 선택합니다. 선택된 가중치와 Adam 상태를 이어받아 2번째 epoch부터 학습을 계속합니다. 저장된 실행에서는 ±15%가 선택되었습니다.

## 모델 구조

입력은 `3 × 128 × 128` 이미지이며, 출력은 네 클래스의 확률입니다. 각 블록은 `Conv → BatchNorm → ReLU`를 세 번 반복한 뒤 Max Pooling을 적용합니다.

| 단계 | 구성 | 출력 크기 (C × H × W) |
|---|---|---|
| 입력 | RGB MRI | 3 × 128 × 128 |
| Block 1 | Conv 3개, 채널 32 + MaxPool | 32 × 64 × 64 |
| Block 2 | Conv 3개, 채널 64 + MaxPool | 64 × 32 × 32 |
| Block 3 | Conv 3개, 채널 128 + MaxPool | 128 × 16 × 16 |
| Block 4 | Conv 3개, 채널 256 + MaxPool | 256 × 8 × 8 |
| 분류부 | Flatten → Dropout(0.5) → FC(256) → BN → ReLU → Dropout(0.5) → FC(4) → Softmax | 4개 확률 |

모든 합성곱은 커널 3×3, stride 1, padding 1을 사용합니다. Max Pooling은 커널 2×2, stride 2입니다. 과제의 층 계산 기준에 따라 Conv 12개와 FC 2개를 합쳐 14층으로 구성했습니다.

`model(x)`는 Softmax 확률을 반환합니다. 학습·검증의 손실 계산에서는 `return_logits=True`로 Softmax 이전 값을 `CrossEntropyLoss`에 전달합니다.

## 학습 설정

| 항목 | 설정 |
|---|---|
| Optimizer | Adam |
| Loss | CrossEntropyLoss |
| 초기 학습률 | 0.001 |
| Batch size | 32 |
| 최대 epochs | 선택된 후보의 첫 epoch를 포함해 20 |
| 학습률 조절 | 검증 손실이 3 epochs 연속 개선되지 않으면 1/10로 감소 |
| Early stopping | 검증 손실이 5 epochs 연속 개선되지 않으면 종료 |
| 체크포인트 | 검증 정확도가 가장 높은 모델 저장; 동률이면 기존 모델 유지 |
| Random seed | 42 |

각 epoch의 학습·검증 손실과 정확도를 기록합니다. 최종 테스트에서는 최적 체크포인트를 불러와 예측을 한 번 계산하고, 이 예측을 모든 테스트 지표와 시각화에 사용합니다.

## 실험 결과

아래 수치는 노트북에 저장된 실행 결과입니다.

| 지표 | 결과 |
|---|---:|
| 선택된 epoch | 20 |
| 최적 검증 정확도 | 93.04% |
| 테스트 정확도 | **70.05% (276 / 394)** |
| Macro F1-score | **0.6719** |
| 오분류 이미지 수 | 118 / 394 |

| 클래스 | Precision | Recall | F1-score | 테스트 이미지 수 |
|---|---:|---:|---:|---:|
| Glioma | 0.8621 | 0.2500 | 0.3876 | 100 |
| Meningioma | 0.7538 | 0.8522 | 0.8000 | 115 |
| No tumor | 0.5789 | 0.9429 | 0.7174 | 105 |
| Pituitary tumor | 0.8438 | 0.7297 | 0.7826 | 74 |
| **Macro average** | **0.7597** | **0.6937** | **0.6719** | **394** |

검증 정확도와 테스트 정확도 사이에 차이가 있으며, 특히 Glioma의 테스트 recall이 0.25로 낮습니다. 전체 정확도뿐 아니라 클래스별 오류를 함께 살펴볼 필요가 있음을 보여주는 결과입니다.

원본·증강 이미지 비교, 학습 곡선, 개수와 행별 백분율을 표시한 혼동행렬, 정답·예측 라벨을 붙인 오분류 이미지 8장은 [노트북의 출력](Brain_Tumor_MRI_Classification.ipynb)에서 확인할 수 있습니다.

시드는 고정되어 있지만 실행 환경과 패키지 버전에 따라 재실행 결과가 달라질 수 있습니다. 저장된 실행 로그에는 Tesla T4 GPU와 PyTorch `2.14.1+cu130`이 기록되어 있으며, 전체 의존성 버전은 별도로 고정되어 있지 않습니다.

## 생성되는 결과 파일

결과는 `OUTPUT_ROOT/<실행 시각>/`에 저장됩니다.

| 파일 | 내용 |
|---|---|
| `best_model.pt` | 최적 모델 가중치, 선택 epoch, 검증 정확도, 증강 강도, 클래스 순서, 정규화 통계, 입력 크기 |
| `class_distribution.csv` | 클래스별 데이터 개수 |
| `augmentation_trials.csv` | 두 증강 후보의 첫 epoch 성능과 선택 결과 |
| `history.csv` | epoch별 학습률·학습/검증 손실·정확도 |
| `test_predictions.csv` | 테스트 이미지별 정답·예측·클래스별 확률 |
| `test_metrics.csv` | 클래스별 및 macro 평가 지표 |
| `summary.csv` | 테스트 정확도, 최적 epoch, 최적 검증 정확도 |
| `augmentation.png` | 원본 1장과 증강 이미지 6장 |
| `learning_curves.png` | 학습·검증 손실 및 정확도 곡선 |
| `confusion_matrix.png` | 개수와 행별 백분율을 표시한 혼동행렬 |
| `misclassified.png` | 오분류 이미지와 정답·예측 라벨; 오분류가 있을 때 생성 |

저장된 노트북 출력에는 모델 가중치가 포함되지 않습니다. 재학습 없이 추론하려면 별도로 저장된 `best_model.pt`가 필요합니다.

## 과제 및 참고 자료

`Assignment-Detail.pdf`의 모델 구조와 학습 조건을 따랐으며, 수업 교안 `CNN-Dataset_Class.pptx`와 `Training Pipeline.pptx`의 Dataset·DataLoader 및 학습·평가 흐름을 바탕으로 구현했습니다.
