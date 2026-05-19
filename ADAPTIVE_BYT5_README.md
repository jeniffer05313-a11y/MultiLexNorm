# MultiLexNorm2026 Adaptive ByT5 실험 파이프라인

이 문서는 라틴계열 언어와 한국어/태국어/일본어 같은 ByT5 취약 언어를 나누어 실험하기 위한 재현 가능한 실행 방법을 정리합니다.

## 추가된 파일

- `adaptive_byt5_experiment.py`: 언어별 MFR/ByT5 학습, 추론, validation ERR 평가, 결과 저장 스크립트
- `merge_language_predictions.py`: 언어별 `predictions.json` 결과 병합 및 zip 생성 스크립트
- `nonlatin_transforms.py`: `ko/th/ja/vi` 내부 표현 변환 및 원문 스크립트 복원 도구
- `requirements-adaptive.txt`: Colab/GPU 또는 로컬 실험용 선택 설치 패키지

기존 `demo.ipynb`, `utils.py`, `MultiLexNorm_TeamCode.ipynb`, `train_de_nl.ipynb`는 실험 자산으로 유지합니다.

## 연구 아이디어

- ÚFAL 방식은 lexical normalization을 ByT5 fine-tuning 문제로 보고, 문장 안의 대상 단어를 sentinel marker로 표시한 뒤 정규화된 대상 단어만 생성합니다.
- MultiLexNorm++는 기존 MultiLexNorm 접근이 라틴/유럽 언어 중심이며, Korean/Thai에서는 byte-level 표현이 너무 길고 비효율적일 수 있음을 보여줍니다.
- 이 파이프라인은 언어별 전략을 비교합니다.
  - 라틴계열 언어: native text + ByT5/MFR + 보수적 filtering
  - `ko/th/ja`: `native`, `decompose`, `latin`, `safe` 표현 비교
  - 최종 제출 파일: 내부 표현이 아니라 원래 기대되는 스크립트로 복원된 `pred` 저장

## Hugging Face 로그인

데이터셋이 인증을 요구하는 경우 토큰을 코드에 하드코딩하지 말고 환경이나 CLI 로그인을 사용합니다.

```bash
huggingface-cli login
```

Colab에서는 필요하면 다음처럼 환경 변수나 notebook secret을 사용하세요.

```python
from huggingface_hub import login
login()
```

## 설치

기존 baseline만 실행할 때는 `requirements.txt`를 사용할 수 있습니다. ByT5 학습/추론까지 하려면 별도 파일을 설치합니다.

```bash
pip install -r requirements-adaptive.txt
```

`requirements-adaptive.txt`는 Windows 호환성을 위해 오래된 `pyarrow==14.0.2` 같은 강한 pin을 피합니다.

## 빠른 MFR 표현 비교

```bash
python nonlatin_experiment.py --lang ko --variant native --model mfr --eval-dev --output-dir results/nonlatin/ko_native_mfr --no-zip
python nonlatin_experiment.py --lang ko --variant decompose --model mfr --eval-dev --output-dir results/nonlatin/ko_decompose_mfr --no-zip
python nonlatin_experiment.py --lang ko --variant latin --model mfr --eval-dev --output-dir results/nonlatin/ko_latin_mfr --no-zip
```

## 작은 ByT5 smoke test

로컬에서는 긴 학습을 자동으로 돌리지 말고 아주 작은 샘플만 확인합니다.

```bash
python adaptive_byt5_experiment.py --lang ko --variant latin --model byt5 --train-byt5 --eval-dev --max-train-examples 64 --max-eval-examples 32 --epochs 1 --batch-size 2 --output-dir results/adaptive_byt5/ko_latin_smoke --no-zip
```

`--max-eval-examples`는 trainer 평가 예제와 최종 dev smoke 평가 범위를 작게 제한하기 위한 옵션입니다. 정식 dev 평가에서는 이 옵션을 빼세요.

## ko/th/ja 표현 variant 실험

GPU 환경에서 언어와 variant를 바꿔가며 실행합니다.

```bash
python adaptive_byt5_experiment.py --lang ko --variant native --model byt5 --train-byt5 --eval-dev --epochs 3 --batch-size 4 --fp16 --output-dir results/adaptive_byt5/ko_native_byt5 --no-zip
python adaptive_byt5_experiment.py --lang ko --variant decompose --model byt5 --train-byt5 --eval-dev --epochs 3 --batch-size 4 --fp16 --output-dir results/adaptive_byt5/ko_decompose_byt5 --no-zip
python adaptive_byt5_experiment.py --lang ko --variant latin --model byt5 --train-byt5 --eval-dev --epochs 3 --batch-size 4 --fp16 --output-dir results/adaptive_byt5/ko_latin_byt5 --no-zip

python adaptive_byt5_experiment.py --lang th --variant latin --model byt5 --train-byt5 --eval-dev --epochs 3 --batch-size 4 --fp16 --output-dir results/adaptive_byt5/th_latin_byt5 --no-zip
python adaptive_byt5_experiment.py --lang ja --variant latin --model byt5 --train-byt5 --eval-dev --epochs 3 --batch-size 4 --fp16 --output-dir results/adaptive_byt5/ja_latin_byt5 --no-zip
```

## 라틴계열 언어 ByT5 실험

라틴계열 언어는 기본적으로 `native` 표현을 사용합니다.

```bash
python adaptive_byt5_experiment.py --lang de --variant native --model byt5 --train-byt5 --eval-dev --epochs 3 --batch-size 4 --fp16 --output-dir results/adaptive_byt5/de_native_byt5 --no-zip
python adaptive_byt5_experiment.py --lang nl --variant native --model byt5 --train-byt5 --eval-dev --epochs 3 --batch-size 4 --fp16 --output-dir results/adaptive_byt5/nl_native_byt5 --no-zip
```

## 결과 파일

각 실험 디렉터리에 다음 파일이 저장됩니다.

- `predictions.json`: 공식 제출 형식과 호환되는 예측 결과
- `metrics.json`: `baseline_acc_lai`, `accuracy`, `ERR` 등 상세 메트릭
- `summary.csv`: 언어/variant/model별 요약 행
- `model/final_model/`: `--train-byt5` 사용 시 저장되는 fine-tuned 모델

## ERR 해석

`utils.evaluate(raw, norm, pred)`를 그대로 사용합니다.

- `baseline_acc_lai`: 아무것도 바꾸지 않았을 때의 baseline accuracy
- `accuracy`: 전체 token accuracy
- `ERR`: 실제로 normalization이 필요한 token에서 얼마나 오류를 줄였는지 보는 핵심 지표

variant 비교는 같은 언어의 validation ERR을 기준으로 합니다. 예를 들어 `ko_native_byt5`, `ko_decompose_byt5`, `ko_latin_byt5` 중 ERR이 가장 높은 결과를 해당 언어의 후보로 선택합니다.

## 언어별 결과 병합

선택한 언어별 결과를 하나의 `predictions.json`으로 병합합니다.

```bash
python merge_language_predictions.py --inputs results/adaptive_byt5/de_native_byt5/predictions.json results/adaptive_byt5/ko_latin_byt5/predictions.json --output-dir results/final_adaptive --zip
```

생성 파일:

- `results/final_adaptive/predictions.json`
- `results/final_adaptive/merge_summary.json`
- `results/final_adaptive.zip`

## 주의

- Hugging Face token은 코드에 쓰지 않습니다.
- Codabench 제출은 자동으로 하지 않습니다.
- full ByT5 학습은 로컬 터미널에서 자동 실행하지 말고 Colab/GPU에서 실행하세요.
- `train_de_nl.ipynb`와 기존 팀 notebook은 덮어쓰지 않습니다.
