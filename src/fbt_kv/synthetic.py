"""Token-aligned associative and latest-write retrieval examples."""

import random

import numpy as np


TASKS = ("associative", "latest_write")
SPLIT_POOL = {"train": 10_000, "dev": 30_000, "test": 50_000}


def build_example(tokenizer, length, distance, task, split, seed, tiny=False):
    rng = random.Random(seed)
    pool = range(SPLIT_POOL[split], SPLIT_POOL[split] + 9000)
    answer_number, old, key, *distractors = rng.sample(pool, 11)
    decoy_ids, decoy_values = distractors[:4], distractors[4:]
    if tiny:
        answer = {"train": 97, "dev": 107, "test": 117}[split] + rng.randrange(8)
        ids = np.asarray([rng.randrange(2, 80) for _ in range(length + 1)], dtype=np.uint16)
        answer_start = length - 1
        query = answer_start - 1
        record_end = query - distance
        if record_end < 1:
            raise ValueError("Tiny synthetic distance exceeds available prompt")
        ids[record_end - 1] = answer
        ids[query] = 87 if task == "associative" else 88
        ids[answer_start:] = [answer, 91]
        return ids, {"task": task, "target_distance": distance, "distance": distance,
                     "record_end": record_end, "query_start": query, "answer_start": answer_start,
                     "answer_end": length + 1, "answer_ids": [answer, 91], "answer": str(answer)}

    if task == "associative":
        decoys = [f"Key quartz_{i}: value amber_{v}." for i, v in zip(decoy_ids, decoy_values)]
        before = "Records:\n" + "\n".join(decoys[:2]) + "\n"
        record = f"Key cedar_{key}: value lime_{answer_number}."
        afterward = "\n" + "\n".join(decoys[2:])
        question = f"What is the value of cedar_{key}?"
        answer = f"lime_{answer_number}"
    elif task == "latest_write":
        initialization = [f"Register R{i} is {v}." for i, v in zip(decoy_ids[:2], decoy_values[:2])]
        before = f"Register R{key} is {old}.\n" + "\n".join(initialization) + "\n"
        record = f"Update: Register R{key} is now {answer_number}."
        afterward = "\n" + "\n".join(f"Update: Register R{i} is now {v}."
                                         for i, v in zip(decoy_ids[:2], decoy_values[2:]))
        question = f"What is the current value of R{key}?"
        answer = str(answer_number)
    else:
        raise ValueError(f"Unknown synthetic task {task}")

    suffix = f"\nQuestion: {question}\nAnswer:"
    words = [rng.choice((" field", " entry", " line", " note")) for _ in range(length)]
    front, gap = max(0, length - distance - 100), max(0, distance - 40)
    for _ in range(12):
        leading = "Archive:" + "".join(words[:front]) + ".\n"
        record_end_char = len(leading + before + record)
        gap_text = "".join(words[-gap:]) if gap else ""
        prompt = leading + before + record + afterward + gap_text + suffix
        text = f"{prompt} {answer}."
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        ids = encoded.input_ids
        offsets = encoded.offset_mapping
        first_query_char = len(prompt) - len(suffix) + 1
        record_end = sum(end <= record_end_char for _, end in offsets)
        query_start = next(i for i, (_, end) in enumerate(offsets) if end > first_query_char)
        actual_distance = query_start - record_end
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False, verbose=False)
        answer_start = len(prompt_ids)
        if ids[:answer_start] != prompt_ids:
            raise ValueError("The tokenizer fused the prompt and answer boundary")
        if len(ids) == length + 1 and actual_distance == distance and 1 <= answer_start < len(ids):
            return np.asarray(ids, dtype=np.uint16), {
                "task": task, "target_distance": distance, "distance": actual_distance,
                "record_end": record_end, "query_start": query_start, "answer_start": answer_start,
                "answer_end": len(ids), "answer_ids": ids[answer_start:],
                "answer": answer, "distractor_values": decoy_values,
                "old_value": old if task == "latest_write" else None,
                "record_id": key, "distractor_ids": decoy_ids if task == "associative" else decoy_ids[:2],
            }
        gap_delta = distance - actual_distance
        gap += gap_delta
        front += length + 1 - len(ids) - gap_delta
        if min(front, gap) < 0 or max(front, gap) > len(words):
            break
    raise ValueError(f"Synthetic prompt cannot fit length {length} and distance {distance}")
