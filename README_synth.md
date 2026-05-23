# MultiLexNorm2026 ByT5 합성 데이터 실험

이 스크립트는 언어 하나를 골라 ByT5를 학습하고 dev 세트에서 ERR/Accuracy를 계산합니다. 팀원은 `--lang`만 바꿔서 자기 언어를 실행하면 됩니다. 결과 JSON 형식은 기존 병합 노트북과 같은 `raw`, `norm`, `pred`, `ERR`, `Accuracy`, `languages`를 유지합니다.

## Colab 준비

Google Drive를 마운트한 뒤 프로젝트 폴더에서 패키지를 설치합니다.

```bash
pip install -r requirements-synth.txt
```

HuggingFace 로그인이 필요하면 토큰을 코드에 하드코딩하지 말고 Colab secret/environment variable로 `HF_TOKEN`을 설정하거나, 별도로 다음 명령을 실행합니다.

```bash
huggingface-cli login
```

## 언어별 실행

독일어 예시:

```bash
python run_language_synth_byt5.py \
  --lang de \
  --use_synthetic_pretrain \
  --synthetic_multiplier 5 \
  --synthetic_steps 2000 \
  --finetune_epochs 10 \
  --batch_size 8 \
  --grad_accum 4 \
  --run_name de_synth_v1
```

다른 팀원은 `--lang`과 `--run_name`만 바꾸면 됩니다.

```bash
python run_language_synth_byt5.py --lang nl --use_synthetic_pretrain --run_name nl_synth_v1
python run_language_synth_byt5.py --lang da --use_synthetic_pretrain --run_name da_synth_v1
python run_language_synth_byt5.py --lang it --use_synthetic_pretrain --run_name it_synth_v1
```

기본 모델은 `google/byt5-small`입니다. 합성 데이터 pretraining은 먼저 noisy-clean 토큰 예시로 task-adaptive pretraining을 하고, 그 다음 실제 MultiLexNorm train 데이터로 fine-tuning합니다.

## 출력 위치

언어별 전체 산출물은 아래 폴더에 저장됩니다.

```text
/content/drive/MyDrive/인지개과제/results/{lang}_{run_name}/
```

주요 파일:

- `final_{lang}_byt5_synth.json`: 기존 제출/병합 형식의 예측 파일
- `config.json`: 실행 옵션
- `metrics.json`: ERR, Accuracy, MFR 비교, skipped row 통계
- `examples.csv`: raw/norm/pred가 다른 예시 일부
- `checkpoint-final/`: 평가 재실행용 체크포인트

병합 노트북에서 쉽게 읽을 수 있도록 같은 JSON을 아래에도 복사합니다.

```text
/content/drive/MyDrive/인지개과제/final_{lang}_byt5_synth.json
```

## 평가만 다시 실행

이미 저장된 체크포인트로 validation 평가만 다시 하고 싶을 때:

```bash
python run_language_synth_byt5.py \
  --lang de \
  --eval_only \
  --checkpoint_path /content/drive/MyDrive/인지개과제/results/de_de_synth_v1/checkpoint-final \
  --run_name de_synth_v1_eval
```

## MFR 비교

스크립트는 가능한 경우 `/content/utils.py`의 `counting`, `mfr`, `evaluate`를 사용합니다. 없으면 호환 fallback으로 계산합니다. 실행 후 `metrics.json`과 콘솔 로그에서 다음 값을 확인하세요.

- `MFR ERR`
- 기존 `final_{lang}_byt5.json`이 있으면 synthetic 없는 ByT5 ERR
- synthetic pretraining을 사용한 이번 ByT5 ERR
- MFR 대비 차이

합성 데이터 pretraining이 항상 ERR을 올리지는 않습니다. 최종 병합에 쓰기 전에 반드시 dev ERR을 기존 ByT5와 MFR보다 좋아졌는지 비교하세요.

## 전체 병합

언어별 파일이 준비되면 다음처럼 합칩니다. synth 파일이 없으면 기존 ByT5 파일로 fallback할 수 있습니다.

```bash
python merge_language_predictions.py \
  --langs en,hr,de,nl,sl,sr,da,it,vi \
  --pattern final_{lang}_byt5_synth.json \
  --fallback_pattern final_{lang}_byt5.json \
  --output /content/drive/MyDrive/인지개과제/combined_result.json
```

병합 스크립트도 `ERR`와 `Accuracy`를 하드코딩하지 않고 전체 `raw/norm/pred`에서 다시 계산합니다.

## 옵션 메모

- `--changed_only`: `raw != norm` 토큰 위주로 학습합니다.
- `--include_unchanged_ratio`: unchanged 토큰 일부를 포함해 과교정을 줄입니다.
- `--variant native`: 기본값입니다. `decompose`, `latin`, `safe`도 있지만 출력 복원이 불안정할 수 있어 `metrics.json`에 경고가 저장됩니다.
- `--disable_post_filter`: 빈 출력, 너무 긴 출력, special token 등 보수적 필터를 끕니다.
- `--synthetic_steps`: 기본 2000 step입니다. 과제 실험용으로 너무 무겁지 않게 잡아 두었고, 필요하면 늘릴 수 있습니다.
