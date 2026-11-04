"""Teacher-forced sequence likelihoods and explicit greedy decoding; no synthetic scores."""

import math
from dataclasses import dataclass

import torch

from weightforge.config import get_settings
from weightforge.core.errors import Invalid
from weightforge.evaluation.schemas import ExampleScore, ExecutionCounts, MetricObservation, PanelResult


@dataclass
class Job:
    tokens: list[int]
    start: int
    logit_ids: tuple[int, ...] = ()


def observations(examples, requirements):
    result = {}
    for requirement in requirements:
        metric = requirement.metric
        tokens = 0
        if metric in {"accuracy", "logit_difference"}:
            values = [getattr(item, metric) for item in examples if getattr(item, metric) is not None]
            value = sum(values) / len(values) if values else None
            count = len(values)
        else:
            target = metric == "mean_target_logprob"
            valid = [item for item in examples if (item.target_tokens if target else item.lm_tokens) > 0]
            tokens = sum(item.target_tokens if target else item.lm_tokens for item in valid)
            total = sum(item.target_logprob_sum if target else item.lm_nll_sum for item in valid)
            value = total / tokens if tokens else None
            if not target and value is not None:
                value = math.exp(value) if value < 709 else None
            count = len(valid)
        result[metric] = MetricObservation(
            value=value,
            examples=count,
            tokens=tokens,
            missing_reason=None
            if value is not None
            else "No applicable scores or finite metric; inspect task coverage",
        )
    return result


class Measurement:
    def __init__(self, handle, protocol, counts: ExecutionCounts):
        self.handle, self.protocol, self.counts = handle, protocol, counts
        self.context = min(get_settings().max_evaluation_context_tokens, handle.config.max_position_embeddings)

    def encode(self, text):
        if len(text) > 65536:
            raise Invalid("Evaluation text exceeds the encoding budget")
        ids = self.handle.tokenizer.encode(text, add_special_tokens=False)
        if not ids or any(type(value) is not int or not 0 <= value < self.handle.config.vocab_size for value in ids):
            raise Invalid("Evaluation text must encode to nonempty valid token IDs")
        return ids

    def fit(self, prefix, suffix=(), *, generation=False, reserve=0):
        reserve = max(reserve, self.protocol.max_new_tokens if generation else len(suffix))
        excess = max(0, len(prefix) + reserve - self.context)
        if reserve >= self.context or (excess and self.protocol.context_policy == "reject"):
            raise Invalid(
                "Evaluation sequence exceeds context budget; select explicit left truncation or shorten inputs"
            )
        return prefix[excess:] + list(suffix), len(prefix) - excess, excess

    def forward(self, sequences):
        width = max(map(len, sequences))
        if len(sequences) * width * self.handle.config.vocab_size * 32 > get_settings().max_evaluation_logit_bytes:
            raise Invalid("Evaluation padded logits exceed the configured byte budget")
        if self.counts.forward_invocations >= 4096:
            raise Invalid("Evaluation exceeded the 4096-forward invocation cap")
        parameter = next(self.handle.module.parameters())
        pad = self.handle.tokenizer.pad_token_id
        if pad is None:
            pad = self.handle.tokenizer.eos_token_id
        if pad is None:
            pad = 0
        if type(pad) is not int or not 0 <= pad < self.handle.config.vocab_size:
            raise Invalid("Invalid evaluation padding token")
        ids = torch.full((len(sequences), width), pad, dtype=torch.long, device=parameter.device)
        mask = torch.zeros_like(ids)
        for index, sequence in enumerate(sequences):
            ids[index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long, device=parameter.device)
            mask[index, : len(sequence)] = 1
        self.counts.forward_invocations += 1
        self.counts.sequences += len(sequences)
        self.counts.input_tokens += sum(map(len, sequences))
        with torch.inference_mode():
            logits = self.handle.module(input_ids=ids, attention_mask=mask, use_cache=False).logits
        if (
            tuple(logits.shape) != (len(sequences), width, self.handle.config.vocab_size)
            or not torch.isfinite(logits).all()
        ):
            raise Invalid("Invalid or non-finite evaluation logits")
        return logits

    def score(self, jobs):
        results = []
        for begin in range(0, len(jobs), self.protocol.batch_size):
            batch = jobs[begin : begin + self.protocol.batch_size]
            logits = self.forward([job.tokens for job in batch])
            for index, job in enumerate(batch):
                selected = logits[index, job.start - 1 : len(job.tokens) - 1].detach().cpu().double()
                wanted = torch.tensor(job.tokens[job.start :], dtype=torch.long)
                logprobs = selected.log_softmax(dim=-1).gather(1, wanted[:, None]).flatten()
                first = selected[0, list(job.logit_ids)].tolist() if job.logit_ids else None
                results.append((float(logprobs.sum()), len(wanted), first))
            del logits
        return results

    def generate(self, prefixes):
        outputs = []
        eos = self.handle.tokenizer.eos_token_id
        for begin in range(0, len(prefixes), self.protocol.batch_size):
            batch = prefixes[begin : begin + self.protocol.batch_size]
            sequences = [list(prefix) for prefix in batch]
            generated = [[] for _ in batch]
            stops = ["token_limit"] * len(batch)
            active = list(range(len(batch)))
            for _ in range(self.protocol.max_new_tokens):
                logits = self.forward([sequences[index] for index in active])
                remaining = []
                for row, index in enumerate(active):
                    token = int(logits[row, len(sequences[index]) - 1].argmax())
                    generated[index].append(token)
                    sequences[index].append(token)
                    self.counts.generated_tokens += 1
                    if self.protocol.stop_on_eos and eos is not None and token == eos:
                        stops[index] = "eos"
                    else:
                        remaining.append(index)
                active = remaining
                del logits
                if not active:
                    break
            for values, stop in zip(generated, stops):
                text = self.handle.tokenizer.decode(
                    values, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                if len(text) > 32768:
                    raise Invalid("Generated conversation text exceeds the history byte budget")
                outputs.append((text, stop))
        return outputs

    def match(self, actual, expected):
        if self.protocol.match == "strip":
            actual, expected = actual.strip(), expected.strip()
        return float(actual == expected)

    def prepare_record(self, record):
        prefix = self.encode(record.prompt)
        if record.task == "conversation":
            for turn in record.turns:
                target = self.encode(turn.target)
                if len(target) > 128:
                    raise Invalid("Evaluation answers exceed 128 tokens")
                initial = self.encode(f"system: {record.prompt}\nuser: {turn.user}\nassistant: ")
                self.fit(initial, generation=True)
                self.fit(initial, target)
            return
        if record.task == "lm":
            tokens, _, _ = self.fit(prefix)
            if len(tokens) < 2:
                raise Invalid("LM examples require at least two tokens")
        else:
            answers = record.choices if record.task == "choice" else [record.target]
            if record.contrast is not None:
                answers = [*answers, record.contrast]
            for answer in answers:
                target = self.encode(answer)
                if len(target) > 128:
                    raise Invalid("Evaluation answers exceed 128 tokens")
                self.fit(prefix, target)
            if record.task == "completion":
                self.fit(prefix, generation=True)

    def panel(self, panel, indexed_records):
        scores, jobs, descriptors, prefixes = [], [], [], []
        groups = {}
        for ordinal, record in indexed_records:
            group_key = ("imported", record.group_id) if record.group_id is not None else ("record", ordinal)
            if group_key not in groups:
                groups[group_key] = f"group-{len(groups) + 1:05d}"
            base = {
                "example_id": f"record-{ordinal + 1:08d}",
                "group": groups[group_key],
                "relation": record.relation,
                "task": record.task,
            }
            if record.task == "conversation":
                # Conversations execute serially within each generated history.
                scores.extend(self.conversation(record, base))
                continue
            item = ExampleScore(**base)
            scores.append(item)
            prefix = self.encode(record.prompt)
            if record.task == "lm":
                tokens, _, excess = self.fit(prefix)
                item.truncated_context_tokens = excess
                jobs.append(Job(tokens, 1))
                descriptors.append((item, record, 1))
            else:
                answers = record.choices if record.task == "choice" else [record.target]
                if record.contrast is not None:
                    answers = [*answers, record.contrast]
                encoded_answers = [self.encode(answer) for answer in answers]
                reserve = max(
                    max(map(len, encoded_answers)), self.protocol.max_new_tokens if record.task == "completion" else 0
                )
                prefix, _, common_excess = self.fit(prefix, reserve=reserve)
                item.truncated_context_tokens = common_excess
                logit_ids = (
                    tuple(answer[0] for answer in encoded_answers)
                    if len(answers) > 1 and all(len(answer) == 1 for answer in encoded_answers)
                    else ()
                )
                for answer in encoded_answers:
                    tokens, start, excess = self.fit(prefix, answer)
                    item.truncated_context_tokens = max(item.truncated_context_tokens, excess)
                    jobs.append(Job(tokens, start, logit_ids))
                descriptors.append((item, record, len(answers)))
                if record.task == "completion":
                    prefix, _, excess = self.fit(prefix, generation=True)
                    item.truncated_context_tokens = max(item.truncated_context_tokens, excess)
                    prefixes.append((item, record, prefix))
        measured = self.score(jobs) if jobs else []
        cursor = 0
        for item, record, count in descriptors:
            values = measured[cursor : cursor + count]
            cursor += count
            if record.task == "lm":
                item.lm_nll_sum, item.lm_tokens = -values[0][0], values[0][1]
                continue
            gold = record.label if record.task == "choice" else 0
            item.target_logprob_sum, item.target_tokens = values[gold][:2]
            if record.task == "choice":
                ranks = [
                    value[0] / value[1] if self.protocol.choice_score == "mean_logprob" else value[0]
                    for value in values
                ]
                item.accuracy = float(max(range(len(ranks)), key=ranks.__getitem__) == gold)
            if len(values) > 1 and all(value[1] == 1 for value in values):
                first = values[gold][2]
                item.logit_difference = float(first[gold] - max(value for i, value in enumerate(first) if i != gold))
        generated = self.generate([entry[2] for entry in prefixes]) if prefixes else []
        for (item, record, _), (text, stop) in zip(prefixes, generated):
            item.accuracy, item.stop_reason = self.match(text, record.target), stop
        scores.sort(key=lambda item: (item.example_id, item.turn or 0))
        metrics = observations(scores, panel.requirements)
        generation_scores = [item for item in scores if item.stop_reason is not None]
        count = len(generation_scores)
        return PanelResult(
            dataset_id=panel.dataset_id,
            split=panel.split,
            role=panel.role,
            status="completed" if all(item.value is not None for item in metrics.values()) else "incomplete",
            metrics=metrics,
            examples=scores,
            groups={
                group: observations([item for item in scores if item.group == group], panel.requirements)
                for group in groups.values()
            },
            eligible_records=len(indexed_records),
            completion_rate=sum(item.stop_reason == "eos" for item in generation_scores) / count if count else None,
            token_limit_rate=sum(item.stop_reason == "token_limit" for item in generation_scores) / count
            if count
            else None,
        )

    def conversation(self, record, base):
        scores, history = [], ""
        for index, turn in enumerate(record.turns):
            prompt = f"system: {record.prompt}\n" + history + f"user: {turn.user}\nassistant: "
            prefix = self.encode(prompt)
            target = self.encode(turn.target)
            prefix, _, common_excess = self.fit(prefix, reserve=max(self.protocol.max_new_tokens, len(target)))
            generated_prefix = prefix
            tokens, start, _ = self.fit(prefix, target)
            logprob, count, _ = self.score([Job(tokens, start)])[0]
            text, stop = self.generate([generated_prefix])[0]
            scores.append(
                ExampleScore(
                    **base,
                    turn=index + 1,
                    challenge=turn.challenge,
                    accuracy=self.match(text, turn.target),
                    target_logprob_sum=logprob,
                    target_tokens=count,
                    stop_reason=stop,
                    truncated_context_tokens=common_excess,
                )
            )
            if record.history_policy == "carry":
                history += f"user: {turn.user}\nassistant: {text}\n"
        return scores
