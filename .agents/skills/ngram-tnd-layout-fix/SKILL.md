---
name: ngram-tnd-layout-fix
description: Fix vllm-ascend ngram speculative decoding failures where FULL cudagraph and FIA TND layout report queryT mismatching actualSequenceLengthQ. Use when users mention ngram speculative decoding, _pad_query_start_loc_for_fia, uniform_decode_query_len, FULL cudagraph, TND layout, or errors like "queryT(16) must be equal to the last element of actualSequenceLengthQ(13)".
allowed-tools: Read, Grep, Glob, Edit, MultiEdit, Bash
---

# Ngram TND Layout Fix

## Goal

Patch vllm-ascend so ngram speculative decoding does not misclassify non-uniform decode batches as uniform batches when FULL cudagraph padding is active.

The target file is usually:

```text
vllm_ascend/worker/model_runner_v1.py
```

The target function is:

```python
_pad_query_start_loc_for_fia()
```

## Failure Signature

Use this skill when the user reports an NPU FIA/TND layout failure similar to:

```text
RuntimeError: npu_fused_infer_attention_score_out_symint NPU function error
When layout is TND, queryT(16) must be equal to the last element of actualSequenceLengthQ(13)
```

Typical runtime conditions:

- ngram speculative decoding is enabled.
- FULL cudagraph mode is enabled.
- FIA uses TND layout.
- `uniform_decode_query_len` is greater than 1, commonly `1 + spec_token_num`.
- A batch has real query lengths such as `[4, 4, 4, 1]` but is padded to 16 tokens.

## Root Cause

The old uniform-batch check only verifies padded token arithmetic:

```python
if num_tokens_padded == num_reqs_padded * self.uniform_decode_query_len:
```

That is not sufficient. In the failing case:

```text
real query lengths:      [4, 4, 4, 1]
query_start_loc:         [0, 4, 8, 12, 13]
num_tokens_padded:       16
num_reqs_padded:         4
uniform_decode_query_len: 4
```

The old condition evaluates true because `16 == 4 * 4`, but the real total query length is still `13`. The uniform branch does not add a dummy request boundary, so FIA later sees:

```text
actual_seq_lengths_q[-1] == 13
queryT == 16
```

TND layout requires those values to match, so the operator fails.

## Correct Fix

In `_pad_query_start_loc_for_fia()`, compute `last_loc` before the uniform check and require the real requests to be uniform too:

```python
last_loc = self.query_start_loc.np[num_reqs]
if (num_tokens_padded == num_reqs_padded * self.uniform_decode_query_len
        and last_loc == num_reqs * self.uniform_decode_query_len):
    # Uniform-batch case: num_reqs must be no greater than num_reqs_padded
    assert num_reqs <= num_reqs_padded

    self.query_start_loc.np[num_reqs + 1 : num_reqs_padded + 1] = (
        self.arange_np[1 : num_reqs_padded + 1 - num_reqs] * self.uniform_decode_query_len + last_loc
    )
else:
    # Mixed-batch case: num_reqs must equal num_reqs_padded
    assert num_reqs == num_reqs_padded

    # Insert a dummy request instead of setting query_start_loc[num_reqs] = num_tokens_padded directly
    self.query_start_loc.np[num_reqs_padded + 1] = num_tokens_padded
    num_reqs_padded = num_reqs_padded + 1
```

This preserves the original uniform path for truly uniform real requests, including cases where extra request padding exists. It sends non-uniform ngram decode batches to the mixed-batch path, which appends a dummy boundary at `num_tokens_padded`.

## Do Not Use This Weaker Fix

Do not use this condition:

```python
and self.query_start_loc.np[num_reqs] == num_tokens_padded
```

It fixes the common FULL cudagraph repro where `num_reqs_padded == num_reqs`, but it can misclassify valid cases where the real requests are uniform and `num_reqs_padded > num_reqs`. The correct invariant is:

```python
last_loc == num_reqs * self.uniform_decode_query_len
```

## Workflow

1. Locate `_pad_query_start_loc_for_fia()` in `vllm_ascend/worker/model_runner_v1.py`.
2. Confirm the current code uses the old uniform check or an equivalent insufficient check.
3. Apply the "Correct Fix" above with minimal surrounding changes.
4. Keep the existing mixed-batch dummy request behavior unchanged.
5. Run syntax validation:

```bash
python -m py_compile vllm_ascend/worker/model_runner_v1.py
```

6. If an Ascend/NPU environment is available, reproduce with ngram speculative decoding and FULL cudagraph enabled:
   - Before the fix, generation fails with the TND query length mismatch.
   - After the fix, the same setup should no longer reproduce the failure.

## Using This Skill With Claude Code

This repository stores reusable skills under `.agents/skills`. To make this skill auto-discoverable by Claude Code in a local checkout, copy or sync it to the project skills directory:

```bash
mkdir -p .claude/skills
cp -r .agents/skills/ngram-tnd-layout-fix .claude/skills/
```

Then ask Claude Code to fix the ngram TND layout issue, or invoke the skill directly if your Claude Code version supports skill commands.

## PR Notes

If submitting this fix upstream, include a DCO sign-off in every commit:

```bash
git commit -s -m "Fix FIA query padding for non-uniform ngram decode"
```

If the commit already exists, amend it:

```bash
git commit --amend -s --no-edit
git push --force-with-lease
```

Suggested PR title:

```text
Fix FIA query padding for non-uniform ngram decode
```

Suggested testing note:

```text
Tested with ngram speculative decoding and FULL cudagraph enabled in the affected environment. Before this patch, the service failed during generation with the FIA TND layout error. After applying this patch, the same setup no longer reproduced the failure. Also ran: python -m py_compile vllm_ascend/worker/model_runner_v1.py
```
