# FBT / Hybrid KV-cache

[Temporal Residual на SmolLM2-135M Base, T0–T6](#temporal135) · [Обучение 135M с нуля](#smollm2-135m-с-нуля)

В профиле пилота E0–E4 сравнивают латентную обратную связь при сокращении KV-cache на SmolLM2-360M. Все варианты используют одни pretrained Llama-блоки, RoPE, токенизатор и связанный embedding / LM head.

| Hydra | Глобальные / локальные слои | Обратная связь | Trainable параметры |
|---|---:|---|---:|
| `experiment=e0` | 32 / 0 | Нет | 361 821 120 |
| `experiment=e1` | 4 / 28 | Нет | 361 821 120 |
| `experiment=e2` | 4 / 28 | FULL attention output | 365 753 308 |
| `experiment=e3` | 4 / 28 | FAR с полным softmax-знаменателем | 365 753 308 |
| `experiment=e4` | 4 / 28 | Нормированный last hidden до final RMSNorm | 362 066 881 |

Локальное окно включает текущий токен. FAR на позиции `i` содержит ключи `j <= i-W+1` и впервые подаётся получателю на `i=W`. Глобальный residual по-прежнему получает FULL attention. Каждый подготовительный проход пересчитывает backbone под `no_grad`. В последнем проходе градиент проходит через P, U, gate и весь Llama backbone. Только последний проход вычисляет training loss. Конфигурация пилота задаёт один K=3 на каждые десять optimizer steps и K=2 для остальных шагов E2–E4.

`decode_step` обязан начинаться с пустого состояния для нового примера. На каждом локальном слое выделяется отдельный кольцевой буфер не длиннее W, на глобальном хранится весь префикс. Последовательность позиций RoPE сохраняется после вытеснения. После approximate prefill KV и компактный carry соответствуют финальному проходу. Метрики различают exact, parallel_K и approximate-prefill continuation.

## Установка на сервере

Проверяемая комбинация Python 3.12, Torch 2.7.1 + CUDA 12.6 и Transformers 4.51.3. У A100 используется FlashAttention 2. Wheel должен совпадать с Torch, Python и C++ ABI. Команды для Linux x86_64 с C++11 ABI и CUDA 12.6:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-lock.txt
pip install -e . --no-deps
pip install --no-deps 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/flash_attn-2.8.3.post2%2Bcu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl#sha256=1acb95a0758941925d91e7a6d87ad826cb8eff83458810f746497d4086139c5d'
```

При наличии общего совместимого Torch можно выбрать его интерпретатор через `FBT_PYTHON` и поставить оставшиеся пакеты в частный каталог. Добавьте этот каталог и `src` в `PYTHONPATH`. `requirements-lock.txt` фиксирует Python-пакеты сверх Torch и GPU wheel. [FlashAttention 2.8.3.post2](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3.post2)

## Модель и данные

```bash
fbt action=prepare_model model.revision=f8027fd0eaeea54caa13c31d31b9fdc459c38b49
```

По умолчанию модель скачивается в `data/model`. Можно зарегистрировать уже скачанный снапшот через `prepare.source=/path/to/snapshot` и указать его исходный commit SHA. `asset_manifest.json` содержит хеши весов и токенизатора. Обучение и оценка читают веса локально из указанного каталога. [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M)

```bash
fbt action=prepare_data \
  data.fineweb=/path/to/fineweb-edu-parquet data.fineweb_revision=DATASET_SHA \
  data.pg19=/path/to/pg19 data.pg19_revision=DATASET_SHA
```

FineWeb-Edu поддерживает локальные Parquet, Arrow streams от Hugging Face и JSONL с полем `text`. Для PG-19 укажите каталог с официальными `train/`, `validation/`, `test/`. Каждый split может содержать книги `.txt` или те же форматы шардов. Перед запуском задайте идентификаторы именно тех снапшотов, которые расположены на сервере. FineWeb делится по SHA-256 текста до выборки окон. PG-19 сохраняет официальное разделение по книгам. В подготовленном корпусе отбрасываются полные дубликаты текста. Поиск near-duplicates и проверка пересечения с pretraining SmolLM2 остаются отдельными задачами. [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) · [PG-19](https://github.com/google-deepmind/pg19)

Train corpus содержит 48 830 последовательностей по 2048 входных токенов. Каждый блок из десяти содержит восемь окон FineWeb-Edu, одно PG-19, одно synthetic. Две синтетические задачи используют разные диапазоны ключей и значений для train/dev/test. Для синтетики маска включает ответ и завершающую точку. Prompt IDs доступны как префикс строки токенов до `answer_start`. `train_manifest.json`, `eval_manifest.json` и sidecar JSONL фиксируют порядок, IDs документов, offsets, границы ответов и хеши. Данные не pack-ятся, BOS/EOS не добавляются автоматически. При недостатке окон подготовка завершается с недостающими квотами. Для ограниченного теста можно установить меньшие `data.train_sequences`, `data.natural_per_length` и `data.synthetic_per_bin` в отдельную папку.

### Аудит подготовленного корпуса

```bash
fbt action=verify_data data.prepared_dir=data/prepared out=data/prepared
```

Команда сверяет SHA-256 всех выходных файлов и токенизатора, квоты и порядок общего train-потока, допустимые token IDs, границы синтетических ответов, разбиения по документам и точные дубликаты окон между split. Если рядом с исходными данными лежит `source_manifest.json`, команда также сверяет размеры и SHA-256 перечисленных исходных файлов и принадлежность книг официальным спискам PG-19. Результат и максимальный объём в целых optimizer batches сохраняются в `corpus_verification.json`. Для PG-19 одна книга может дать по одному окну на разных длинах внутри своего официального split.

## Проверки и профиль

```bash
OMP_NUM_THREADS=2 FBT_MODEL_PATH="$PWD/data/model" python -m pytest -q -rs -m 'not cuda'
fbt --config-name smoke out=runs/smoke data.prepared_dir=runs/smoke/data

export FBT_MODEL_PATH="$PWD/data/model" FBT_REAL_GPU=1 FBT_REQUIRE_CUDA=1
srun --nodes=1 --ntasks=1 --cpus-per-task=6 --gres=gpu:1 --time=00:12:00 \
  python -m pytest -q -rs -s -m cuda
```

CPU smoke создаёт маленькие тестовые данные, обучает все пять вариантов на двух шагах, сохраняет checkpoints, загружает их для exact evaluation, запускает бенчмарк и собирает отчёт. GPU smoke проверяет FlashAttention на GQA, обе реализации FAR и по одному шагу SmolLM2 для каждого эксперимента. `far_direct` — стабильный default. `near_subtract` доступен для предварительной калибровки и может терять точность при малой массе FAR. Не меняйте метод после калибровки. Dense attention ограничен 512 токенами и предназначен для тестов. При отсутствии FA2 длинный запуск завершается ошибкой.

Короткая проверка DDP на двух GPU после CPU smoke:

```bash
srun --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=gpu:2 --time=00:06:00 \
  python -m torch.distributed.run --standalone --nproc_per_node=2 -m fbt_kv.cli \
  --config-name smoke action=train out=runs/ddp-smoke data.prepared_dir=runs/smoke/data \
  training.device=cuda training.dtype=bf16 training.micro_batch_sequences=1 \
  model.attention_backend=flash_attn2
```

## Полный запуск на Slurm

На уже подготовленном сервере используйте его проверенное окружение:

```bash
cd ~/fbt
export FBT_PYTHON=/data/shared/specdec_team/.venv/bin/python
export PYTHONPATH="$PWD/.deps:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

При установке в собственный venv достаточно его активировать и оставить `FBT_PYTHON=python`. Для каждого запуска используйте новый каталог.

```bash
bash scripts/submit_pilot.sh --check --out runs/pilot
bash scripts/submit_pilot.sh --dry-run --out runs/pilot

# Отправляет целиком 20-часовую задачу, включая основное обучение.
bash scripts/submit_pilot.sh --submit --out runs/pilot

# Сокращённый слот на 15 часов.
bash scripts/submit_pilot.sh --submit --total-hours 15 --out runs/pilot-15h
```

`--check` проверяет веса и токенизатор, SHA-256 подготовленных train/eval файлов, квоты и свободное место. `--dry-run` только печатает команды. `--submit` запрашивает один узел с четырьмя GPU, 24 CPU и 96 GiB RAM на 20 часов по умолчанию или на 15 часов с `--total-hours 15`. Каждый параллельный шаг запрашивает 12 GiB RAM на GPU через `FBT_STEP_MEMORY_GIB`. Лог Slurm будет в `runs/slurm/fbt-JOBID.log`.

Внутри слота preflight запускает CUDA-проверки и измеряет E0–E3 по одному GPU и E4 через DDP на четырёх. По скоростям отдельно для K=1/2/3 и лимиту корпуса вычисляется общий бюджет N* с запасом 15%. Явно фиксируются параметры профиля, версия кода и тип GPU. При N* ниже 3 млн автоматическое обучение останавливается после калибровки для разбора throughput. Основные запуски E0–E3 идут параллельно до 12 часов, E4 занимает до 3 часов. На оценку и итоговый отчёт остаётся до 3 часов. В 15-часовом варианте бюджеты составляют 2 часа на preflight, 8 часов на параллельные E0–E3, 2 часа на E4 и 3 часа на оценку с резервом. Для него N* вычисляется заново.

После прерванного слота можно повторить preflight и продолжить с сохранённых optimizer states:
```bash
bash scripts/submit_pilot.sh --submit --resume --total-hours 15 --out runs/pilot
```
Этот режим сохраняет прежний `N*` и warmup, если новый профиль укладывает их в выделенное время. Старый preflight и журнал этапов перемещаются в `runs/pilot/restarts/`. Варианты без сохранённых шагов стартуют с base.

Для отдельного профиля или повторной оценки применяйте `scripts/preflight.sh` и `scripts/run_eval.sh` внутри отдельной Slurm-аллокации на четырёх GPU. С тем же `pilot_plan.json` можно запустить один эксперимент:

```bash
bash scripts/train_slurm.sh e3 out=runs/pilot/E3   training.pilot_plan=runs/pilot/preflight/pilot_plan.json
```

`equal_tokens.pt` появляется на N*. `training.extend_to_time_cap=true` позволяет продолжить до лимита и получить отдельный `time_cap.pt`. Модельные снимки по умолчанию сохраняются в BF16. Для resume используется `resume.pt` с FP32-весами, optimizer, scheduler и RNG каждого rank. Передайте `training.resume=runs/pilot/E3/resume.pt` в той же команде с исходными настройками и world size. При возобновлении в том же каталоге журнал обрезается до сохранённого шага. Если нужен новый лимит времени или повтор отдельного экспериментального этапа, запускайте его через `train_slurm.sh` с `training.max_wall_seconds`.

## Текущие метрики и файлы журнала

```bash
squeue -u "$USER" -o '%.18i %.24j %.10T %.10M %b'
tail -F runs/slurm/fbt-JOBID.log
"$FBT_PYTHON" scripts/watch_metrics.py runs/pilot
"$FBT_PYTHON" scripts/watch_metrics.py --once runs/pilot
tail -n1 runs/pilot/E3/metrics.jsonl
```

- `runs/pilot/{E0..E4}/metrics.jsonl` дописывает rank 0 после optimizer step. `training.log_interval` задаёт период, по умолчанию один шаг. Объектив `loss` усредняет CE по последовательностям. `natural_nll` и `synthetic_nll` делятся на число целевых токенов соответствующего источника.
- В строке метрик доступны K, входные и целевые токены, вычислительные forward tokens, learning rates, grad norm до clipping, текущая throughput, VRAM и feedback gates. Для DDP значения loss и NLL собираются со всех rank, а peak VRAM — максимум среди GPU. `input_tokens_per_second` учитывает все проходы K, backward и синхронизацию, измеряя скорость по уникальным входным токенам.
- `status.json` хранит состояние запуска и причину остановки. `checkpoint_status.json` обновляется после записи очередного `resume.pt`. `config.yaml` и `environment.json` фиксируют настройки, команду, ревизии и окружение.
- `phase_events.jsonl` записывает старты и завершения Slurm-шагов, их команды, elapsed и GPU-hours. `phase_status.json` показывает их коды выхода. `preflight/pilot_plan.json` содержит измеренные скорости и общий N*.
- В `eval/<этап>/<эксперимент>/` доступны `eval_status.json`, отдельные примеры в `eval_examples.jsonl` и итоги в `eval_results.jsonl`. Ступени exact 16 → 32 → 64 добавляют новые примеры. Повтор этапа продолжает сохранённое вычисление. `benchmark_results.jsonl` содержит параметры и замеры KV, prefill, TTFT и decode throughput.

## Оценка, память и отчёт

```bash
COMMON=(experiment=e3 inference.checkpoint=runs/pilot/E3/equal_tokens.pt out=runs/pilot/eval/E3)

srun --gres=gpu:1 --time=00:30:00 fbt action=evaluate "${COMMON[@]}" inference.limit=16
srun --gres=gpu:1 --time=00:30:00 fbt action=evaluate "${COMMON[@]}" inference.mode=grid inference.limit=64
srun --gres=gpu:1 --time=00:30:00 fbt action=evaluate "${COMMON[@]}" \
  inference.suite=synthetic inference.limit=64 inference.greedy_limit=8
srun --gres=gpu:1 --time=00:10:00 fbt action=benchmark "${COMMON[@]}" \
  inference.mode=parallel inference.k=2 inference.batch_size=8 inference.bench_capacity=8192
fbt action=report report_root=runs/pilot out=runs/pilot/report
```

Отдельная exact-оценка всех пяти сохранённых чекпоинтов на полных наборах test 2K запускается через Slurm:

```bash
sbatch --nodes=1 --ntasks=1 --cpus-per-task=24 --gres=gpu:4 --mem=96G --time=02:00:00 \
  --output=runs/slurm/fbt-exact-%j.log scripts/run_pilot.sh --stage evaluate --execute --exact-only \
  --total-hours 2 --out runs/pilot inference.batch_size=16
```

Эта команда использует 64 естественных окна и 64 синтетических примера на эксперимент. Для всех синтетических примеров пишет teacher-forced и greedy точность полного ответа.

В exact teacher-forced replay состояние сбрасывается перед каждым batch. `inference.mode=grid` оценивает K=1,2,3,4,8 для feedback-экспериментов. `inference.mode=approx` оценивает хвост после `inference.prompt_length`. `inference.length=4096` или 8192 использует соответствующий набор natural. При оценке снимков backend и FAR наследуются от обучения. Опция `inference.override_backend=true` разрешает явный диагностический override. Greedy для synthetic сравнивает ID ответа с завершающей точкой и берёт предписанное число токенов для примера. Режимы оценки записываются отдельно.

Бенчмарк использует фиксированные токены, CUDA synchronization, warmup и повторы. Вывод содержит время prefill, TTFT до первого argmax, throughput последующего декодирования, выделенные/занятые байты KV, carry и статистику CUDA allocator. Для capacity 8192 prompt по умолчанию содержит 8160 токенов, затем декодируются 32. Отчёт использует общую ступень сохранения и пересечение ID E0–E4 для сравнения exact 2K. В отдельные CSV входят результаты на time cap, paired NLL, exact–K mismatch и бенчмарки. Отсутствующие измерения отображаются как `NA`.

Теоретический BF16 KV на одну последовательность составляет 80/320 MiB при 2K/8K в E0 и 18.75/48.75 MiB в E1–E4. Эти числа описывают K/V; реальный VRAM дополнительно включает веса, carry и рабочие буферы. Качество, throughput и N* получают из фактических запусков.

## Допущения пилота

- `G=1` и K-pass обучение приближают точную рекурсию. E2/E3 добавляют ~3.9 млн параметров относительно E1. E4 реализует контроль с компактным last-hidden carry, вдохновлённый FBT.
- Основной CUDA-метод `far_direct` избегает BF16 cancellation. Для сохранения одинакового обычного attention path реализация запрашивает LSE отдельным FA2 вызовом. Дополнительная работа учитывается в калибровке.
- Cache работает с equal-length batches. Exact generation поддерживает фиксированное число токенов; остановка по EOS и variable-length batches остаются расширениями.
- Используются полные document hashes, одно зерно обучения и общий набор данных. Степень обобщения на другие seeds и пересечение с pretraining не определены.

## Проверено на сервере

- CPU-тесты включают загрузку зафиксированных весов, подсчёт параметров, работу реального токенизатора с локальными тестовыми шардами, причинность и точный resume. Логиты E0 совпали с HF FP32 на длинах 1, 9 и 33.
- Один Slurm-запуск на A100-SXM4-80GB выполнил семь CUDA-тестов. Каждый из E0–E4 сделал один шаг с реальными весами. Для E3 прошёл exact decode за окном W=256. При T=263 и W=256 относительная RMS-ошибка FAR к плотному эталону составила 0.257% для `far_direct` и 2.23% для `near_subtract`.
- Slurm smoke на двух A100 выполнил два шага с accumulation, общим batch из четырёх последовательностей и записью полного checkpoint. Прошли CPU end-to-end smoke для пяти вариантов и dry run 20-часового плана.
- CUDA-бенчмарк базовых весов с B=1 и BF16 измерил физические 80/320 MiB KV в E0 и 18.75/48.75 MiB в E3 при 2K/8K. Carry E3 занял ещё 1024 байта. Это измерение cache, дообучение в бенчмарке не выполнялось.

Полный корпус на сервере подготовлен и проверен. Манифесты и отчёт находятся в `data/prepared/`. Максимум корпуса при батче 16 и лимите 100 млн входных токенов — 3 051 шаг. Калибровка N* на четырёх GPU и сравнение качества обученных моделей выполняются в выделенном пилотном слоте.

## SmolLM2-135M с нуля

### Продолжение E0–E4 от общего E0 на 1 млрд токенов

Сценарий `scripts/continue_135m.sh` рассчитан на базовый запуск `35945` в
`runs/s135/e0-1000000000-2gpu-m4-v1` и исходный корпус
`data/prepared/s135-fw-1000000000-fc9850df`. В серверной копии для продолжений
используются общие каталоги `data`, `runs` и `.deps`. Команды выполняются из корня этой копии.

```bash
# Один раз на CPU при отсутствии подготовленного корпуса. При повторе проверяет готовые файлы.
bash scripts/continue_135m.sh --prepare
bash scripts/continue_135m.sh --dry-run
bash scripts/continue_135m.sh --submit
squeue -r -u "$USER" -o '%.18i %.15j %.10T %.10M %.16b %.24E %R'
```

До завершения базового обучения массив получает зависимость `afterok:35945`.
Когда `equal_tokens.pt` уже доступен, скрипт проверяет его до отправки и допускает
запуск после удаления записи базового задания из Slurm. Каждый элемент массива
повторно проверяет статус `success`, идентификатор запуска, число шагов, бюджет,
манифест и токенизатор перед стартом обучения. При частичном результате завершите
базовый E0 через `bash fbt_2gpu.sh resume` в исходном каталоге. Если массив уже
завершился с ошибкой или отменён, при повторной отправке укажите новый
`FOLLOWUP_OUT` и `BASE_JOB` с номером продолжения.

Индексы 0–4 соответствуют E0–E4. Каждый элемент запрашивает одну GPU, шесть CPU,
48 GiB RAM и до 20 часов (`MINUTES=1200`). Slurm может запустить все пять одновременно.
Вторичная E0 служит контролем с полным вниманием. Веса Llama загружаются строго из
одного E0 через `training.init_checkpoint`. Новые модули feedback инициализируются
с seed 42. Во всех пяти вариантах AdamW, scheduler и счётчики стартуют с нуля.
Стартовые peak LR составляют 1e-4 для backbone и 3e-4 для feedback.

Общий корпус `data/prepared/s135-followup-35945-300m` исключает из train SHA-256
всех документов базового обучения через `data.exclude_train_dir`. Dev и test
копируются побайтно. Цель 300 млн даёт 1 144 шага по 262 144 токена,
итого 299 892 736 новых входных позиций на вариант. При microbatch 4 на одной
GPU накопление составляет 32. Различные варианты проходят одинаковые окна.

```bash
ROOT=runs/s135/from-35945-300m
cat "$ROOT/array.id"
tail -F "$ROOT/e3/metrics.jsonl"
cat "$ROOT/e3/status.json"
# Повторно поставить только прерванные E2 и E4, у которых уже появился resume.pt
bash scripts/continue_135m.sh --resume 2,4
```

Логи Slurm находятся в `$ROOT/slurm/<array_id>_<index>.log`, финальные снимки
в `$ROOT/e0/equal_tokens.pt` … `$ROOT/e4/equal_tokens.pt`. Для оценки укажите
`data.prepared_dir=data/prepared/s135-followup-35945-300m` и путь к нужному снимку.

### Обучение базовой модели

Профиль `scratch135` запускает один выбранный E0–E4. Все варианты получают одинаковый FP32 backbone при одном seed. Инициализатор Llama использует нормальное распределение со стандартным отклонением `1/24`, единичные коэффициенты RMSNorm и общий параметр embedding/LM head. Это стартовая схема для эксперимента. Конфигурация и BPE закреплены на коммите `4e53f736cbb20a9a0f56b4c4bf378d9f306ff915`. [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/4e53f736cbb20a9a0f56b4c4bf378d9f306ff915)

| Вариант | Глобальные слои | Feedback | Уникальные обучаемые параметры при rank=128 |
|---|---|---|---:|
| E0 | Все 30 | Нет | 134 515 008 |
| E1 | 8, 16, 24, 30 | Нет | 134 515 008 |
| E2 | 8, 16, 24, 30 | FULL | 136 726 874 |
| E3 | 8, 16, 24, 30 | FAR | 136 726 874 |
| E4 | 8, 16, 24, 30 | Last hidden | 134 662 465 |

У backbone 28 311 552 параметра в tied embedding и 106 203 456 в остальных слоях. Сравнение E0 и E1 измеряет локализацию. E2–E4 сравниваются с E1 при равных входных токенах. E2 и E3 различаются источником обратной связи. E4 служит компактным контролем на той же гибридной архитектуре. Записывайте время и память отдельно от NLL. [SmolLM2, раздел 6](https://arxiv.org/html/2502.02737v1#S6) · [Latent Feedback, разделы 3–5](https://arxiv.org/html/2611.20404v1)

### Подготовка и проверка на CPU

С чистого checkout установите окружение из раздела «Установка на сервере». На указанном сервере используйте его общий Python и зависимости проекта, указанные ниже. Без GPU для короткого локального теста можно установить CPU Torch 2.7.1 из `https://download.pytorch.org/whl/cpu` и те же остальные зависимости, включая Hydra 1.3.2 и Transformers 4.51.3.

```bash
cd ~/fbt
export FBT_PYTHON=/data/shared/specdec_team/.venv/bin/python
export PYTHONPATH="$PWD/.deps:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
FBT=("${FBT_PYTHON:-python}" -m fbt_kv.cli --config-name scratch135)

# Требует сеть только для шести файлов конфигурации и токенизатора.
env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE "${FBT[@]}" action=prepare_model
# Для уже скачанного каталога этой ревизии добавьте prepare.source=/absolute/path/to/snapshot.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Два локальных шарда, использованные для старого пилота на этом сервере.
export FINEWEB="$PWD/data/raw/fineweb-edu/sample/10BT"
export DATA_REV=fc9850dff5e2d0f8f776efe41b24a1c49556cfc5
# 1 572 864 test targets для отдельной оценки. Для train достаточно train + dev.
"${FBT[@]}" action=prepare_data data.fineweb="$FINEWEB" data.fineweb_revision="$DATA_REV" data.test_input_tokens=1572864
"${FBT[@]}" action=verify_data data.test_input_tokens=1572864
bash scripts/pretrain_135m.sh --check --experiment e0 --gpus 4 --out runs/s135/e0
bash scripts/pretrain_135m.sh --dry-run --experiment e0 --gpus 4 --out runs/s135/e0
```

Проверьте точную ревизию имеющихся файлов по их исходному манифесту. Если локальной выборки мало или требуется независимый каталог, следующая команда запрашивает **только перечисленные Parquet-шарды** выбранной ревизии. По сообщению `prepare_data` о доступных и требуемых токенах можно добавить следующие шарды и повторить подготовку. Они занимают несколько гигабайт каждый. Подготовленный поток на 3B требует примерно 6 GB под ID плюс хвост и held-out. Для других бюджетов подставьте соответствующий `training.target_input_tokens`. [FineWeb-Edu sample/10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)

```bash
export FINEWEB="$PWD/data/raw/fineweb-edu-s135"
export DATA_REV=87f09149ef4734204d70ed1d046ddc9ca3f2b8f9
env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE "$FBT_PYTHON" - "$DATA_REV" "$FINEWEB" <<'PY'
import sys
from huggingface_hub import snapshot_download
revision, destination = sys.argv[1:]
snapshot_download("HuggingFaceFW/fineweb-edu", repo_type="dataset", revision=revision,
                  local_dir=destination, allow_patterns=[f"sample/10BT/{i:03d}_00000.parquet" for i in range(5)])
PY
```

`prepare_data` принимает локальные Parquet, Arrow IPC stream/file и JSONL с полем `text`. Подготовка фиксирует порядок шардов, seed и SHA-256 выходных файлов в `packed_manifest.json`. Точный dedup использует SHA-256 UTF-8 после `strip()` и дисковый индекс SQLite. Этот же хеш направляет документ в dev (бакеты 0–4), test (5–9) или train (10–99). BPE вызывается без автоматически добавленных BOS/EOS. Один EOS завершает каждый документ. Внутри окна внимание может проходить через EOS. Состояние feedback и KV создаётся заново для каждого независимого окна. Окно читает `T+1` ID со stride `T`, поэтому последний target одного окна становится первым input следующего. Хвост меньше `T` указан в манифесте. Все `T` позиций входят в loss, поэтому среднее по окнам равно `sum(CE) / n_targets` по optimizer batch. Каждый rank читает часть общего порядка mmap через глобальный индекс. Большой проверенный набор годится для меньшего бюджета. Чтобы добавить test или изменить длину окна уже опубликованного корпуса, подготовьте новый `data.prepared_dir`.

PG-19 и retrieval доступны как дополнительные dev/test наборы. Для PG-19 укажите каталог с официальными `validation/` и `test/` и его ревизию. При `data.pg19=null` команда подготавливает только synthetic. `data.synthetic_per_bin=0` отключает synthetic.

```bash
"${FBT[@]}" action=prepare_diagnostics data.diagnostic_dir=data/diagnostics/scratch135
# Для добавления PG-19 при подготовке задайте также data.pg19 и data.pg19_revision.
```

### Бюджет, профиль и запуск

При `T=2048`, global batch 128 и microbatch 4 на каждом из четырёх GPU накопление равно 8. `B=262144` входных токена на optimizer step при любом числе rank. Если снизить microbatch для памяти, накопление вырастет автоматически. `training.target_input_tokens` задаёт один горизонт на модель, округлённый вниз до целого batch.

| Запрошено | Шаги | Эффективные входные токены | Окна |
|---:|---:|---:|---:|
| 100 000 000 | 381 | 99 876 864 | 48 768 |
| 3 000 000 000 | 11 444 | 2 999 975 936 | 1 464 832 |
| 8 000 000 000 | 30 517 | 7 999 848 448 | 3 906 176 |
| 10 620 345 600 | 40 513 | 10 620 239 872 | 5 185 664 |

AdamW использует FP32 веса и состояния, BF16 autocast и FA2 на A100, clipping 1.0, betas `(0.9, 0.95)`, eps `1e-8`, weight decay `0.1` на матрицах. Длинный контекст требует доступной FA2. При стандартном warmup первые `ceil(0.02 × steps)` обновлений используют множители `1/warmup … 1`. После плато последние `ceil(0.20 × steps)` обновлений проходят по cosine до `0.1×peak` на последнем шаге. Если горизонт короткий, decay занимает только оставшиеся после warmup шаги. Горизонт из одного шага при настройках по умолчанию использует peak. Настройки `training.peak_lr`, `training.feedback_lr_multiplier`, `training.warmup_fraction`, `training.decay_fraction` и `training.min_lr_ratio` доступны через Hydra. `1e-3` — начальный кандидат. Для короткой проверки `5e-4` и `1e-3` используйте отдельные каталоги с одинаковым горизонтом, `training.stop_after_steps=60 training.dev_interval=20`, затем сравните train/dev NLL, clipping и gates. Основную проверку проводите на dev.

В одном уже выделенном Slurm-узле можно измерить или запустить один вариант. `--profile` по умолчанию делает 10 шагов прогрева и 50 измеряемых шагов на заданном world size. Снижение `training.measure_steps` и `training.profile_warmup_steps` допустимо для smoke, но оставляйте достаточно измерений для K=3 при сравнении feedback.

```bash
salloc --nodes=1 --ntasks=1 --cpus-per-task=24 --gres=gpu:4 --time=00:40:00
bash scripts/pretrain_135m.sh --profile --experiment e0 --gpus 4 --out runs/s135/profile-e0
# В уже выделенном 20-часовом слоте используйте --run с отдельной директорией.
# bash scripts/pretrain_135m.sh --run --experiment e0 --gpus 4 --out runs/s135/e0
exit
```

`profile.json` содержит число наблюдений при каждом K, throughput по самому медленному rank и peak allocated/reserved VRAM, время подготовки и прогрева. Замер update исключает периодические dev и checkpoint, для которых оставлен резерв. В 20-часовом слоте 85% дают 61 200 секунд. Для 3B нужно около 49 020 входных токенов/с на узел, для 8B — 130 720, для 10.62B — 173 540. Это требуемые скорости. Профиль показывает достижимые целые шаги и остаток для следующей аллокации. Бюджет и LR сохраняются при продолжении.

Далее `--submit` отправляет одну задачу на один узел с одним `srun`-процессом, который поднимает один `torchrun` на `--gpus` rank. `--minutes` задаёт длительность (по умолчанию 1200). `--partition` и `--gres` поддерживают настройки кластера, например `--gres gpu:a100` при типизированных GRES. На заданном сервере используется нетипизированный `gpu`. Каждый пример ниже — отдельная задача. На сервере запускайте GPU-команды через Slurm.

```bash
bash scripts/pretrain_135m.sh --submit --experiment e0 --gpus 4 --out runs/s135/e0
bash scripts/pretrain_135m.sh --submit --resume --experiment e0 --gpus 4 --out runs/s135/e0
bash scripts/pretrain_135m.sh --submit --experiment e3 --gpus 4 --out runs/s135/e3 -- training.micro_batch_sequences=2
bash scripts/pretrain_135m.sh --submit --experiment e4 --gpus 1 --out runs/s135/e4-100m -- training.target_input_tokens=100000000
```

На собственной GPU-машине без Slurm эквивалентный запуск можно выполнить локальным `torchrun` с явным `training.require_slurm=false` и своим `FBT_PYTHON`, например `$PWD/.venv/bin/python`. Для одной GPU используйте `--nproc-per-node=1 training.world_size=1`.

```bash
"$FBT_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=4 \
  -m fbt_kv.cli --config-name scratch135 action=train experiment=e0 out=runs/s135/local-e0 \
  training.world_size=4 training.require_slurm=false
```

Каждые 250 шагов сохраняется атомарный `resume.pt`. Слоты Slurm посылают сигнал перед дедлайном, а тренер заканчивает уже начатый optimizer update. Прерванный прогон имеет статус `partial`. `resume.pt` сохраняет FP32, optimizer, RNG всех rank, LR horizon и следующее окно. `time_cap.pt` доступен для оценки частичного прогона, `equal_tokens.pt` — при достижении цели. Возобновляйте из исходной директории с теми же данными, геометрией batch и расписанием. Временно уменьшенный `training.stop_after_steps` для проверки можно убрать при resume. Scratch snapshots занимают около 0.5 GB каждый, resume с состояниями AdamW — около 1.5 GB.

### Метрики, отдельная оценка и smoke

```bash
squeue -u "$USER"
tail -F runs/s135/e0/metrics.jsonl
jq -c 'select(.dev != null) | {optimizer_step,dev}' runs/s135/e0/metrics.jsonl | tail -1
"${FBT[@]}" action=report report_root=runs/s135/e0 out=runs/s135/summary-e0
```

Rank 0 пишет одну строку JSONL после обновления. В ней есть train NLL, входные и целевые токены, сумма `K×B` для forward без пересчётов checkpointing, уникальные позиции и доля корпуса, LR по группам, grad norm/clipping, gates, elapsed, GPU-hours, скорость узла и peak VRAM. Значение `flops` оставлено пустым. Dev каждые 500 шагов и в конце использует одинаковый поток примерно 1.57M targets. E0/E1 логируют `parallel_K1`, E2–E4 — `parallel_K4` и `exact` на фиксированных двух окнах. Результаты отдельных rank агрегируются по `nll_sum/target_tokens`. Slurm лог сохраняется в `runs/s135/<run>/slurm/<job>.log`.

Ниже — отдельная оценка и KV benchmark внутри выделенного GPU-слота либо через `srun` с выделением GPU. Модель собирается из сохранённой архитектуры со строгой загрузкой checkpoint. Каталог `assets.path` можно перенести и указать новое местоположение. Для проверки CPU на коротком T добавьте `training.device=cpu inference.dtype=fp32 inference.override_backend=true model.attention_backend=dense`.

```bash
srun --nodes=1 --ntasks=1 --gres=gpu:1 "${FBT[@]}" action=evaluate experiment=e0 \
  inference.checkpoint=runs/s135/e0/equal_tokens.pt inference.split=test inference.mode=parallel inference.k=1 out=runs/s135/eval-e0
srun --nodes=1 --ntasks=1 --gres=gpu:1 "${FBT[@]}" action=evaluate experiment=e3 \
  inference.checkpoint=runs/s135/e3/equal_tokens.pt inference.split=test inference.mode=exact inference.limit=2 out=runs/s135/eval-e3-exact
srun --nodes=1 --ntasks=1 --gres=gpu:1 "${FBT[@]}" action=evaluate experiment=e3 \
  inference.checkpoint=runs/s135/e3/equal_tokens.pt data.diagnostic_dir=data/diagnostics/scratch135 \
  inference.suite=synthetic inference.mode=exact inference.limit=16 inference.greedy_limit=4 out=runs/s135/eval-e3-retrieval
srun --nodes=1 --ntasks=1 --gres=gpu:1 "${FBT[@]}" action=benchmark experiment=e3 \
  inference.checkpoint=runs/s135/e3/equal_tokens.pt inference.mode=parallel inference.k=4 out=runs/s135/bench-e3
srun --nodes=1 --ntasks=1 --gres=gpu:1 "${FBT[@]}" action=generate experiment=e3 \
  inference.checkpoint=runs/s135/e3/equal_tokens.pt 'inference.prompt=Once upon a time'
```

Сопоставляйте test результаты при одинаковых `inference.split`, `inference.limit`, длине, методе и `K`. `inference.suite=pg19` использует отдельный набор PG-19. Для feedback результаты полного parallel K=4 и небольшой exact выборки целесообразно хранить отдельно.

```bash
# CPU тесты, включая FP32 parity и двухпроцессный Gloo с resume.
OMP_NUM_THREADS=1 "$FBT_PYTHON" -m pytest -q -m 'not cuda'
# Опционально на GPU. Проверяет 9Q/3KV и один BF16 update при T=2048 у E0/E3/E4.
export FBT_S135_ASSETS="$PWD/data/assets/scratch135" FBT_REAL_S135_GPU=1
srun --nodes=1 --ntasks=1 --cpus-per-task=6 --gres=gpu:1 --time=00:15:00 \
  "$FBT_PYTHON" -m pytest -q -s -m cuda -k 'flash_attention or scratch135'

# Короткий CPU/Gloo CLI smoke. Достаточно небольшого JSONL или первых документов локального FineWeb-Edu.
SMOKE=(data.prepared_dir=runs/s135/smoke-data data.dev_input_tokens=16 training.target_input_tokens=32
       training.seq_len=8 training.global_batch_sequences=2 training.micro_batch_sequences=1
       training.world_size=2 training.device=cpu training.dtype=fp32 model.attention_backend=dense
       model.checkpoint_layers=false 'training.checkpoint_fractions=[1.0]')
"${FBT[@]}" action=prepare_data "${SMOKE[@]}" data.fineweb="$FINEWEB" data.fineweb_revision="$DATA_REV"
DDP=("$FBT_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=2 -m fbt_kv.cli --config-name scratch135)
OMP_NUM_THREADS=1 "${DDP[@]}" action=train "${SMOKE[@]}" out=runs/s135/ddp-smoke training.stop_after_steps=1
OMP_NUM_THREADS=1 "${DDP[@]}" action=train "${SMOKE[@]}" out=runs/s135/ddp-smoke training.resume=runs/s135/ddp-smoke/resume.pt
```

<a id="temporal135"></a>
## Temporal Residual на SmolLM2-135M Base

В профиле `temporal135` все пять моделей дообучаются с одних [весов Base](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/4e53f736cbb20a9a0f56b4c4bf378d9f306ff915). T0 тоже проходит весь бюджет. T1 и T2 адаптируют механизмы [The Temporal Residual](https://arxiv.org/abs/2611.29843). T4 и T6 проверяют гипотезу о вкладе трёх групп блоков. Модель, данные, длина контекста и режим обучения отличаются от статьи.

| Hydra | Carry следующей позиции | Уникальных параметров | K / G |
|---|---|---:|---:|
| t0 | Нет, обычная Llama | 134 515 008 | 1 / 1 |
| t1 | φ(B) | 134 515 764 | 4 / 2 |
| t2 | φ(WB) | 134 847 540 | 4 / 2 |
| t4 | φ(B + P) | 134 517 492 | 4 / 2 |
| t6 | φ(W(B + P)) | 134 849 268 | 4 / 2 |

Каждый из 60 подслоёв читает смесь старых A и B до штатной нормализации. Один выход y прибавляется к A и с множителем s к B. В LM head идёт только нормированный A. Коэффициенты чтения начинаются с (1, 0), s с 1. Поправка P суммирует поканально взвешенные разности A между embedding и выходами блоков 10, 20, 30 до финальной нормы. Разности вычисляются в FP32. Начальные δ и M в W = I + M нулевые. φ применяет RMS-нормализацию с ε=1e−5 и обучаемым gain, инициализированным RMS исходного embedding.

У TR перенос между проходами сдвигается на один токен с нулём слева. Первые два прохода идут без графа, градиент из четвёртого проходит через carry третьего. Каждый пример начинается с нулевого состояния. При exact replay нужен один проход на токен, все 30 слоёв хранят полный causal KV с GQA 9Q/3KV и RoPE. Дополнительный постоянный carry на последовательность занимает 1152 байта в BF16 или 2304 в FP32. Обучение также расходует память на активации. Parallel prefill с продолжением использует KV и последний carry финального прохода, это приближение.

### Подготовка и проверка

Работайте из корня checkout с этим профилем. На сервере отдельная копия находится в `/home/nzibnickij/fbt-tr135`. При установке в основной checkout используйте `/home/nzibnickij/fbt`. Для новой среды см. раздел установки выше.

```bash
cd /home/nzibnickij/fbt-tr135
export FBT_PYTHON=/data/shared/specdec_team/.venv/bin/python
export PYTHONPATH="$PWD/.deps:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
TR=("$FBT_PYTHON" -m fbt_kv.cli --config-name temporal135)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"${TR[@]}" action=prepare_model prepare.source=/data/shared/hf/SmolLM2-135M
"${TR[@]}" action=verify_data
bash scripts/temporal_135m.sh --help
ARGS=(--variants t0,t1,t2,t4,t6 --gpus 4 --minutes 1200 --budget auto --out runs/tr135/series01)
bash scripts/temporal_135m.sh --check "${ARGS[@]}"
bash scripts/temporal_135m.sh --dry-run "${ARGS[@]}"
```

Альтернатива локальному импорту при доступе к HF — `env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE "${TR[@]}" action=prepare_model`. Только явная подготовка может скачать файлы. Проверяются SHA-256 всех файлов, включая `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` для model.safetensors. В `data/assets/temporal135` публикуется отдельный каталог с манифестом. Повторный запуск проверяет уже установленную копию.

`data/prepared/s135-fw-1000000000-fc9850df` открывается через PackedCorpus только для чтения. В нём 999 817 216 train-позиций и по 768 окон dev и test. На окно приходится 2049 ID с шагом 2048 и одним сдвигом labels, все 2048 целей участвуют в CE. Внутренний EOS сохраняет непрерывный поток. Порядок окон одинаков, без повторного обхода и без пропуска данных после профиля. Проверяются ревизии, BPE, размеры, хеши и разбиение документов. Пересечение с исходным pretraining SmolLM2 неизвестно.

### Серия в Slurm

Одна подача после проверки. Один узел, одна задача Slurm, 24 CPU, 96 GiB RAM, 4 GPU, 1200 минут суммарно. Варианты идут последовательно. Внутри каждого этапа один srun запускает один torchrun с четырьмя процессами.

```bash
bash scripts/temporal_135m.sh --submit "${ARGS[@]}"
```

Автоплан измеряет каждый вариант заново с Base, FA2, BF16 autocast и activation checkpointing. После 5 прогревочных и 20 измеряемых обновлений берётся скорость входных токенов узла по среднему времени самого медленного rank на каждом шаге. В `profiles/T6/seed42/profile.json` и аналогах есть n, P50/P90, VRAM и скорость. Время подготовки и профиля уже вычтено из общего слота. Для кандидатов 500M, 250M, 200M, 100M прогноз равен сумме effective / скорость по вариантам, делённой на (1 − резерв), плюс час на оценку. Резерв от 15% увеличивается при больших измеренных накладных расходах. Стоимость dev, сохранений, K8 и exact заранее неизвестна. Час на оценку — допущение. Если 100M не помещаются, останутся профили и статус insufficient_time. Можно выбрать отдельные слоты с общим фиксированным бюджетом.

План, настройки, замеры и прогнозы записываются в `series_plan.json`. У каждого реального запуска свежие веса, оптимизатор, RNG и курсор. Заранее заданные `--tokens` никогда автоматически не уменьшаются из-за времени. Без `--budget auto` или `--tokens` запрошено 250M. Для запуска одного варианта замените t4 на t0, t1, t2 или t6 и выберите новый путь. Доступны 1, 2 или 4 GPU, а также `--partition`, `--gres gpu:a100` и `--mem 128G`.

```bash
bash scripts/temporal_135m.sh --dry-run --variants t4 --gpus 4 --minutes 1200 --tokens 250000000 --out runs/tr135/t4-fixed
bash scripts/temporal_135m.sh --submit --variants t4 --gpus 1 --minutes 1200 --tokens 250000000 --seed 43 --out runs/tr135/t4-seed43
```

Внутри уже полученной аллокации на четыре GPU можно выполнить `bash scripts/temporal_135m.sh --run "${ARGS[@]}"` без sbatch. Для отдельного профиля и последующего запуска в той же или новой подходящей аллокации используйте эти команды по очереди.

```bash
P=(--variants t0,t1,t2,t4,t6 --gpus 4 --budget auto --out runs/tr135/profile01)
bash scripts/temporal_135m.sh --profile "${P[@]}" --minutes 60
bash scripts/temporal_135m.sh --run --resume "${P[@]}" --minutes 1200
```

При OOM запустите новую серию и профиль с `--micro 2` в новом каталоге. При четырёх GPU накопление вырастет с 4 до 8. Сохраняйте одинаковую геометрию в сравниваемых запусках. Для partial используйте исходный набор аргументов с `--resume`. Завершённые модели пропускаются. Для pending после завершения обучения достаточно отдельного этапа оценки. Он восстанавливает список вариантов и seed из плана, GPU для оценки можно сменить. Во время активного запуска смотрите журналы, команду отчёта выполняйте после освобождения каталога.

```bash
squeue -u "$USER" -o "%.18i %.15j %.8T %.10M %.10l %R"
ROOT=runs/tr135/series01
cat "$ROOT/series_status.json"
tail -n 20 "$ROOT"/slurm/*.log
tail -F "$ROOT/runs/T0/seed42/metrics.jsonl"

# Выберите действие для текущего состояния серии
bash scripts/temporal_135m.sh --submit --resume "${ARGS[@]}"
bash scripts/temporal_135m.sh --submit-eval --gpus 4 --minutes 120 --out runs/tr135/series01
bash scripts/temporal_135m.sh --report --out runs/tr135/series01
```

### Протокол, метрики и оценка

На шаг приходится 64 × 2048 = 131 072 входных токена. При 250M получаем 1907 шагов, 249 954 304 токена на модель, 58 шагов разогрева и 382 шага cosine decay. Для пяти моделей это 1 249 771 520 входных позиций и 4 249 223 168 forward-token evaluations без повторного вычисления активаций. FLOPs и backward этим счётчиком не измеряются. Запрос ровно 1 млрд превышает ёмкость текущего корпуса на один полный batch после округления.

Все веса и AdamW в FP32, β=(0.9, 0.95), ε=1e−8, clipping 1.0, decay 0.1 только на матрицах backbone. Peak LR для backbone, rA/rB/s и γ равны 8e−6, 1e−2, 3e−4 по мотивам приложения A. Для M и δ выбраны 3e−4 и 1e−3, Hydra overrides `training.tr_matrix_lr` и `training.tr_delta_lr`. Эти два LR, размер batch и cosine вместо square-root decay — решения пилота. Разогрев 3%, плато, последние 20% до 1% peak. Подбирайте настройки по dev.

В `runs/T6/seed42` и аналогах лежат config.yaml, environment.json, status.json и metrics.jsonl. На шаге 0 записан исходный dev, дальше — train NLL, LR групп, норма до clipping и доля clipping, счётчики токенов, время, скорость и память. Поле tr содержит диагностику потоков и градиентов на первом, каждом сотом и последнем шаге. Dev каждые 500 шагов на первых 128 окнах, в конце на всём split с отдельным quick_nll на тех же 128. Resume сохраняется каждые 250 шагов и при мягкой остановке. Снимки на 25/50/75/100%, финальный equal_tokens.pt и промежуточный time_cap.pt при неполном запуске. За 240 с до лимита Slurm запрашивает остановку, тренер также оставляет 180 с на сохранение. После принудительного SIGKILL доступен только последний полностью записанный снимок.

После обучения идёт оценка по окнам в `eval/` с продолжением по sample ID. На dev сравниваются K=2/4/8, на полном test основной показатель — NLL при K=8, T0 всегда K=1. Exact на первых 8 общих test-окнах сравнивается с параллельными проходами на тех же позициях. При смене знака или расхождении от половины эффекта планируется расширение до 32 окон. Можно сразу указать `--exact 32`. Режимы carry_off и delta_off проверяют вмешательство в обученную модель на dev. Carry_off сохраняет обновления B внутри позиции.

В `report/` лежат comparison.csv, paired_deltas.csv и comparison.md. Главные контрасты T4−T1 и T6−T2, отрицательная ΔNLL означает улучшение. Пересчёт PPL даёт exp(NLL). На полном test считаются 95% парные интервалы по соседним блокам из восьми окон, 2000 повторов с seed 42. Для малой exact-выборки приведены число окон и парные разности. По parallel нельзя уверенно судить об exact decode. Один seed не оценивает разброс между запусками, малые эффекты стоит перепроверить на других seeds и другом сегменте train. NLL на FineWeb не измеряет reasoning.

Примеры независимой диагностики после обучения. Синтетика использует уже подготовленный набор при совпадении хеша BPE и допустимых ID. Она не участвует в выборе бюджета.

```bash
CKPT=runs/tr135/series01/runs/T6/seed42/equal_tokens.pt
GPU=(srun --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=6 --mem=32G --time=60)
T6=("${TR[@]}" experiment=t6 "inference.checkpoint=$CKPT")
"${GPU[@]}" "${T6[@]}" action=evaluate inference.split=test inference.mode=exact inference.limit=8 out=runs/tr135/check-t6
"${GPU[@]}" "${T6[@]}" action=evaluate inference.suite=synthetic data.diagnostic_dir=data/prepared inference.mode=exact inference.greedy_limit=8 out=runs/tr135/retrieval-t6
"${GPU[@]}" "${T6[@]}" action=generate 'inference.prompt=Once upon a time' inference.generation_tokens=32
"${GPU[@]}" "${T6[@]}" action=benchmark inference.mode=parallel inference.k=8 inference.batch_size=1 out=runs/tr135/bench-t6
```

### Короткие тесты

```bash
export OMP_NUM_THREADS=2
"$FBT_PYTHON" -m pytest -q tests/test_temporal.py::test_cycle tests/test_temporal.py::test_two_rank
export FBT_TR_ASSETS="$PWD/data/assets/temporal135"
"$FBT_PYTHON" -m pytest -q -ra tests/test_temporal.py tests/test_temporal_series.py
export FBT_REAL_TR_GPU=1
srun --nodes=1 --ntasks=1 --cpus-per-task=12 --mem=64G --gres=gpu:2 --time=00:20:00 \
  "$FBT_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=2 -m pytest -q -s tests/test_temporal_cuda.py
```

Первые две команды pytest работают на CPU. Переменная FBT_TR_ASSETS включает проверку опубликованных весов. Последняя команда отдельно проверяет CUDA, BF16, FA2, T=2048, DDP, обновления и VRAM для T0 и T6.
