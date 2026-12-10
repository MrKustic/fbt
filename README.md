# FBT / Hybrid KV-cache

E0–E4 сравнивают латентную обратную связь при сокращении KV-cache на SmolLM2-360M. Все варианты используют одни pretrained Llama-блоки, RoPE, токенизатор и связанный embedding / LM head.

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
