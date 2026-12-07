# QLoRA로 만드는 Text-to-SQL

[English](README.md) | **한국어**

Qwen2.5-Coder-1.5B-Instruct를 fine-tune해서, 영어 질문과 DB 스키마를 받아 SQLite 쿼리를 만들게 합니다. 목표는 Colab T4의 메모리 안에서, 학습 때 본 적 없는 DB에서 어댑터가 성능을 얼마나 올리는지 재는 것입니다.

![데모: 처음 보는 school_bus 질문에서 베이스라인은 SQL 에러가 나고 E3 어댑터는 정답과 일치](docs/assets/demo.gif)

*`qlora-r16-lr2e-4-full-e3-incremental` 어댑터로 처음 보는 `school_bus` DB의 질문을
푼 장면입니다. 베이스라인은 존재하지 않는 컬럼을 써서 실패하고(`sql_error`), 어댑터는
`NOT IN`을 써서 정답과 같은 결과를 냅니다.*

## 현재 결과

고정된 dev 부분집합에서 잰 실행 정확도입니다. 학습에 한 번도 쓰지 않은 DB 14개, 질문
278개입니다. 베이스라인과 어댑터는 같은 4-bit 베이스 모델, 같은 프롬프트, 같은 greedy
디코딩을 쓰고, 어댑터를 켜고 끄는 것만 다릅니다.

| 어댑터 | Epoch | 베이스라인 | 어댑터 | 변화 | 95% 구간 |
|---|---:|---:|---:|---:|---|
| `qlora-r16-lr2e-4-full-e1` | 1 | 63.31% | 64.75% | +1.44%p | −3.80 ~ +6.08%p |
| `qlora-r16-lr2e-4-full-e3-incremental` | 3 | 63.31% | **68.71%** | **+5.40%p** | +0.35 ~ +9.78%p |

- 구간은 질문이 아니라 DB를 다시 뽑는 paired bootstrap으로 구했습니다.
- 같은 질문들에서 e3는 e1보다도 앞섭니다: +3.96%p, 구간 +1.48 ~ +6.04%p.
- 채점은 `column_order: any` 규칙을 따릅니다. 이 규칙은 위 dev 결과가 나온 **뒤에**
  도입했습니다. 자세한 내용은 [평가 문서](docs/evaluation.md)를 보세요. 이전 규칙(컬럼
  위치 기준)에서는 e3 향상이 +5.04%p였고 구간이 0에 걸쳐 있었습니다.
- 이 숫자들은 dev 진단용입니다. test 세트는 아직 평가하지 않았고, 최종 설정을 정한 뒤
  한 번만 돌립니다.

## 로컬 또는 Colab에서 실행하기

**Mac / CI: Python 3.12 이상. 모델 가중치나 CUDA 라이브러리는 필요 없습니다.**

```bash
uv sync --frozen
uv run pytest -q
```

**Mac에서 Colab 세션 조작하기:**

```bash
# 이미 Drive가 마운트된 세션 상태 확인
uv run python scripts/colab_training.py status --session sql-resume

# Drive를 마운트한 뒤, 끝나지 않은 학습 이어서 하기
uv run python scripts/colab_training.py resume --session sql-resume --skip-mount --session-hours 2
```

**Colab GPU에서 추론하기** (프로젝트를 설치하고 Drive를 마운트한 상태에서):

```bash
python -m text_to_sql.model.predict \
  --adapter /content/drive/MyDrive/text-to-sql/runs/qlora-r16-lr2e-4-full-e3-incremental/final \
  --db /path/to/database.sqlite \
  --question 'How many users are at least 30 years old?' \
  --mode both --execute
```

**Colab GPU에서 대화형 데모 실행하기.** 처음 보는 dev DB와 질문을 고르거나 직접 질문을
입력할 수 있습니다. 베이스라인과 어댑터의 SQL을 나란히 보여주고, 둘 다 읽기 전용
샌드박스에서 실행해서 정답 쿼리와 결과가 같은지 표시합니다.

```bash
pip install gradio
python -m text_to_sql.demo \
  --adapter /content/drive/MyDrive/text-to-sql/runs/qlora-r16-lr2e-4-full-e3-incremental/final \
  --spider-root /content/drive/MyDrive/text-to-sql/data/spider \
  --phase1 /content/drive/MyDrive/text-to-sql/artifacts/phase1 \
  --share
```

출력된 `gradio.live` 링크를 아무 브라우저에서 열면 됩니다. 이 링크는 임시라서 Colab
셀이나 세션이 멈추면 더 이상 열리지 않습니다.

## 저장과 추론

### 학습 run이 저장하는 것

run마다 Google Drive에 자기 폴더를 가집니다.

```text
runs/<run_name>/
  resume/checkpoint-<step>/   학습 상태 전체 (optimizer, scheduler, RNG, 데이터 위치);
                              optimizer step 20번마다 저장, 최신 2개만 유지
  epochs/epoch-<k>/           epoch이 끝날 때마다 저장하는 어댑터; 지우지 않음
  final/                      어댑터 가중치 + 토크나이저 + identity.json: 추론에 쓰는 결과물
  identity.json               베이스 모델 revision, config 해시, 프롬프트/스키마 버전, 패키지 버전
  train_config.yaml, train_source.py, training.log, status.json
```

저장되는 모델은 LoRA 어댑터(약 17 MB, 파라미터 440만 개)뿐이고, 15억 파라미터 베이스
모델의 복사본은 저장하지 않습니다. 추론할 때 고정된 revision의 베이스 모델을 내려받고
그 위에 어댑터를 붙입니다.

체크포인트는 먼저 로컬 디스크에 쓰입니다. Drive로 복사할 때 모든 파일의 SHA-256 목록을
만들고, Drive에 복사된 파일을 다시 해시해서 확인한 뒤에야 run 정보가 담긴
`COMPLETE.json` 표시를 씁니다. 이 표시가 없거나 run 정보가 다른 체크포인트는 절대 쓰지
않습니다. 연결이 끊기면 조건을 만족하는 가장 최근 체크포인트에서 학습을 이어 갑니다.

### 추론이 진행되는 순서

1. **결과물 확인.** `final/`에 완료 표시가 있어야 하고, 모든 파일이 해시 목록과 일치해야
   하며, 프롬프트와 스키마 버전이 지금 코드와 같아야 합니다. 하나라도 어긋나면 불러오기를
   멈춥니다.
2. **모델 불러오기.** 고정된 revision의 베이스 모델을 4-bit NF4로 불러오고 그 위에
   어댑터를 붙입니다. **베이스라인**은 같은 모델에서 어댑터만 끈 것이라, 두 조건이 가중치,
   토크나이저, 프롬프트를 모두 공유합니다.
3. **프롬프트 만들기.** DB 스키마를 `CREATE TABLE` 텍스트로 바꾸고, 질문과 함께 채팅
   템플릿에 넣습니다.
4. **생성.** greedy 디코딩으로, 전체 2,048 토큰 안에서 최대 256 토큰을 새로 만듭니다.
   프롬프트가 안 들어가거나(`prompt_overflow`) 출력이 한도에서 잘리면(`generation_limit`)
   잘라서 쓰지 않고 실패로 기록합니다.
5. **SQL 추출과 검사.** 답은 그냥 텍스트여도 되고 코드 블록 하나로 감싸도 됩니다. 반드시
   읽기 전용 문장 하나로 파싱되어야 합니다.
6. **안전하게 실행 (선택).** SQL은 별도 프로세스에서 읽기 전용 연결로 실행됩니다. 허용된
   문장과 함수만 쓸 수 있고, 시간, 메모리, 결과 크기에 한도가 있습니다.

## 평가

주 지표는 질문 단위 **실행 정확도(execution accuracy)**입니다.

$$
\mathrm{EX}=\frac{1}{M}\sum_{i=1}^{M}
\mathbf{1}\left[\mathrm{Exec}(\widehat q_i,D_i)
\equiv\mathrm{Exec}(q_i,D_i)\right].
$$

SQL 텍스트가 달라도 정답 쿼리와 같은 결과를 내면 정답입니다. 생성 실패, 잘못된 SQL,
실행 에러는 오답으로 세고 분모에 남깁니다. 정답 쿼리가 순서를 정하지 않으면 행은 순서
없이 비교하고, 컬럼은 순서가 달라도 됩니다. 질문이 아니라 DB 단위로 나누기 때문에, dev와
test의 스키마는 학습 중에 한 번도 보지 않습니다.

전체 규칙, 정답 쿼리 검증, 명령어: [docs/evaluation.md](docs/evaluation.md)

## 모델과 학습 설정

| 설정 | 이 실험 |
|---|---|
| 베이스 모델 | `Qwen/Qwen2.5-Coder-1.5B-Instruct`, revision 고정 |
| 양자화 | 4-bit NF4, double quantization; T4에서 FP16 연산 |
| LoRA | `r=16`, `alpha=32` (scale 2), dropout 0.05 |
| 적용 위치 | attention 블록의 `q_proj`, `k_proj`, `v_proj`, `o_proj`; MLP에는 어댑터 없음 |
| 학습 파라미터 | 1,548,072,448개 중 4,358,144개 (약 0.28%) |
| Optimizer | `paged_adamw_8bit`; 초기 learning rate `2e-4`, cosine 감소, 3% warmup |
| 배치 | microbatch당 2개, gradient accumulation 8번; 실질 배치 16 |
| 데이터 | Spider 학습 DB에서 dev용 DB를 뺀 것; 필터링 후 6,031개 |

어댑터는 모든 linear 층이 아니라 attention에만 붙였습니다. 2·3번째 epoch은 이전 어댑터에서
이어서 학습했고, 그때마다 optimizer와 learning rate 스케줄을 새로 시작했습니다.

## 노트: 학습은 어떻게 동작하나

### 과제

- 입력:
    - 스키마: CREATE TABLE users (id INTEGER PRIMARY KEY, age INTEGER);
    - 질문: How many users are at least 30 years old?
- 출력:
    - SQL: SELECT COUNT(*) FROM users WHERE age >= 30;

### 학습 목표

- $x$를 직렬화한 스키마와 질문, $y=(y_1,\ldots,y_T)$를 EOS가 붙은 정답 SQL, $V$를 모델의 어휘라고 하자. 정답의 앞부분 $y_{\lt t}$가 주어지면 Qwen은 hidden state $h_t$와 어휘 logit $z_t=W_{\mathrm{head}}h_t$를 만든다:

$$
p_{\theta_0,\phi}(y_t=k\mid x,y_{\lt t})
=\frac{\exp(z_{t,k})}{\sum_{j\in V}\exp(z_{t,j})}.
$$

- 베이스 파라미터 $\theta_0$는 고정하고, LoRA 파라미터 $\phi$만 teacher forcing 방식의 다음 토큰 cross-entropy로 최적화한다:

$$
\min_{\phi}\;\mathcal{L}(\phi)
=-\frac{1}{N}\sum_i\sum_{t=1}^{T_i}
\log p_{\theta_0,\phi}(y_{i,t}\mid x_i,y_{i,\lt t}),
\qquad
N=\sum_i T_i
$$

- $N$은 accumulation 구간 안의 정답 토큰 수다. 예시 개수가 아니므로, loss는 토큰 하나당 평균이다.

- SQL과 EOS가 loss에 들어간다. EOS는 멈추는 법을 가르친다. 프롬프트와 패딩의 label은 `-100`이라 cross-entropy에서 무시된다. microbatch는 가장 긴 시퀀스에 맞춰 오른쪽에 패딩하고, 패딩 위치는 `attention_mask=0`이다. 2,048 토큰이 넘는 학습 시퀀스는 버리고 개수를 센다.

### LoRA 업데이트와 초기화

LoRA를 붙인 각 linear 변환에서 (bias는 생략):

$$
u=\widehat W_0 a+\frac{\alpha}{r}B\,A\,\mathrm{Dropout}(a),
\qquad
A\in\mathbb{R}^{r\times d_{\mathrm{in}}},\quad
B\in\mathbb{R}^{d_{\mathrm{out}}\times r}.
$$

- $\widehat W_0$는 NF4로 양자화한 베이스 가중치다. LoRA는 사전학습된 $W_0$가 아니라 학습으로 더해지는 변화 $\Delta W=(\alpha/r)BA$를 분해한다. 그 출력이 베이스 변환에 더해진다.

- PEFT 기본 초기화에서 $A$는 랜덤, $B$는 0이라 처음에는 어댑터가 아무것도 더하지 않는다. 베이스 가중치는 고정된 채로, backpropagation과 AdamW가 이 두 행렬을 업데이트한다.

### 코드 흐름

```text
main() → load_config() → train()
  ├─ build_model_and_tokenizer(): Qwen 불러오기 → k-bit 학습 준비 → LoRA 붙이기
  ├─ prepare_training_data(): 스키마 + 질문 + SQL → 토큰과 마스킹된 label
  ├─ collate(): 예시를 패딩하고 리스트를 텐서로 변환
  ├─ latest_complete_checkpoint(): 이어서 할 체크포인트 검증과 선택
  └─ Trainer.train()
       ├─ Qwen2ForCausalLM.forward(): hidden state → lm_head → logit
       ├─ ForCausalLMLoss(): 다음 토큰 정답을 맞추고 cross-entropy 계산
       ├─ backward(): 어댑터 gradient 누적
       └─ optimizer.step(): accumulation 구간이 끝나면 어댑터 업데이트
```

| 질문 | 여기서 시작 |
|---|---|
| 모델이 보는 텍스트는? | [`build_messages`](src/text_to_sql/model/prompts.py), [`build_supervised_example`](src/text_to_sql/data/prepare.py) |
| 모델과 어댑터는 어디서 만드나? | [`build_model_and_tokenizer`](src/text_to_sql/model/train.py) |
| forward/backward와 업데이트는 누가 하나? | [`Trainer` 설정](src/text_to_sql/model/train.py), [Qwen forward](https://github.com/huggingface/transformers/blob/v5.22.1/src/transformers/models/qwen2/modeling_qwen2.py), [causal LM loss](https://github.com/huggingface/transformers/blob/v5.22.1/src/transformers/loss/loss_utils.py) |
| 끊긴 학습은 어떻게 복구하나? | [`checkpoints.py`](src/text_to_sql/model/checkpoints.py), [`train.py`](src/text_to_sql/model/train.py)의 callback |
| SQL 정답 여부는 어떻게 판단하나? | [`score_prediction`](src/text_to_sql/evaluation/score.py), [`rows_match`](src/text_to_sql/evaluation/compare.py) |
| 저장된 어댑터는 어떻게 불러와서 실행하나? | [`SQLPredictor`](src/text_to_sql/model/predict.py), [`execute_sql`](src/text_to_sql/sql/executor.py) |

## 더 읽을거리

아래 문서는 영어로만 되어 있습니다.

- [평가 규칙과 비교 명령어](docs/evaluation.md)
- [실험 기록](docs/experiments.md), [데이터 카드](docs/data-card.md), [모델 카드](docs/model-card.md)
- [아키텍처](docs/architecture.md), [Colab 명령어 노트북](notebooks/colab-training-runbook.ipynb)
- [QLoRA 논문과 참조 구현](https://github.com/artidoro/qlora)
- [PEFT 어댑터 체크포인트 형식](https://huggingface.co/docs/peft/developer_guides/checkpoint)

베이스 모델은 Apache-2.0으로 배포됩니다. 데이터셋과 의존성은 각자의 조건을 따릅니다. 가중치와 전체 DB는 이 저장소 밖에 보관합니다.
