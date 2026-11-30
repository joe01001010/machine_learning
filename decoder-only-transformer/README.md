# Decoder-only transformer: HW3

The complete experiment now runs from **`main.py`**. See **[RUNNING.md](RUNNING.md)**
for the PyCharm run instructions, smoke mode, configuration, outputs, and the
explicit handling of the handout's architecture ambiguity.

The lesson scripts and walkthrough below show how the individual pieces work.
The final program uses the organized modules in `assignment/` and includes
question/context-conditioned training, both architecture families, depth
comparisons, the Qwen baselines, three-agent evaluation, and report generation.

---

We will build this one small step at a time. The current stopping point is
**Step 16: measure next-token predictions with cross-entropy loss**.

The assignment uses SciQ science questions. Each input combines a question with
its supporting passage; the output is the correct answer written as text.

## Step 1

Open `step_01_format_example.py` in PyCharm, right-click in the editor, and choose
**Run 'step_01_format_example'**. This step needs only Python's standard library.

Expected output:

```text
INPUT (what the model receives):
question: What force pulls objects toward Earth? context: Gravity is the force that pulls objects toward Earth.

TARGET (what the model should learn to generate):
gravity
```

Read the script from top to bottom:

1. `example` holds one question, supporting passage, and correct answer.
2. `prompt` joins the question and passage using the assignment's format.
3. `target` holds the answer that the model will learn to generate.

This is an invented teaching example, not a downloaded SciQ record. The script
only formats text; it does not contain or train a model yet. Later, during
training, we will compare the model's predictions against the target.

Pause here: try changing the question, support, and answer, then run it again.
When this makes sense, the next step is to load the real SciQ dataset and inspect
one record.

## Step 2

Open `step_02_load_sciq.py` in PyCharm, right-click in the editor, and choose
**Run 'step_02_load_sciq'**. No extra packages are needed.

The script downloads the original SciQ ZIP (about 3 MB) into this folder's
ignored `data/` directory on its first run, so that run needs internet access.
Later runs reuse the local file. It reads the training JSON directly from the
ZIP without extracting it.

Focus on these lines first:

```python
example_index = 0
example = train_examples[example_index]
prompt = f"question: {example['question']} context: {example['support']}"
target = example["correct_answer"]
```

`train_examples` is a list containing 11,679 real training examples. Each
`example` is a dictionary, just like the invented dictionary in Step 1.
Index `0` selects the first example. The script prints the available fields,
then formats that example into the same input and target as before.

SciQ also includes three incorrect multiple-choice answers (`distractor1`,
`distractor2`, and `distractor3`). We only use `question`, `support`, and
`correct_answer` for our text-generation task. Some rows have an empty support
passage; this step leaves the data as it is.

Pause here: change `example_index` to `1` and run again. Identify which text is
the question, which is the context, and which is the expected answer. This step
only loads and inspects data. Tokenizing text into numbers comes next.

Dataset reference: [official SciQ card](https://huggingface.co/datasets/allenai/sciq).
The original ZIP URL and its JSON layout are documented in the
[official legacy loader](https://huggingface.co/datasets/allenai/sciq/blob/0c293857408dacf76936b3252881be07a5fb85dc/sciq.py).

## Step 3

Open `step_03_tokenize.py` in PyCharm, right-click in the editor, and choose
**Run 'step_03_tokenize'**. It uses the dataset already downloaded in Step 2
and needs no extra packages or internet connection.

This step has one main idea: text becomes a sequence of integer IDs. First,
tokenization splits text into pieces. Our simple tokenizer uses words and
punctuation as those pieces, keeping uppercase and lowercase distinct. For
example, `"What force?"` becomes `["What", "force", "?"]`.

A vocabulary lists the distinct tokens. Each token gets an ID, and encoding
looks up those IDs:

```text
text -> tokens -> token IDs
```

Focus on these lines:

```python
target_tokens = tokenize(target)
target_ids = [token_to_id.get(token, unknown_id) for token in target_tokens]
```

The second line looks up each token's ID in the `token_to_id` dictionary.
The same token always gets the same ID with this vocabulary. The IDs are
arbitrary labels: a larger ID does not mean a word is more important.
ID `0` is reserved for `<unk>`, used for tokens absent from the vocabulary.
Later, the model will use token IDs to select learned vectors called embeddings.

Before building the vocabulary, this script removes training examples whose
support passage is empty or whitespace, as the assignment requests. It prints
the counts before and after this filtering. `example_index` now refers to this
filtered list. The original ZIP and the earlier scripts stay as they were.

Both training prompts and training answers contribute to one shared vocabulary.
Validation and test data do not contribute. Sorting the vocabulary keeps the
IDs consistent across runs with the same training data. This is a simple
word/punctuation tokenizer; it does not split words into subword pieces.

For the first example, the answer tokens should be:

```text
['mesophilic', 'organisms']
```

The script prints their IDs, then uses those IDs to recover the same token list.
Recovering tokens does not reconstruct the original whitespace.

Pause here: run the script, then change `example_index` to `1` and run again.
The first input token, `question`, should keep the same ID. Its ID comes from
the shared vocabulary, which does not depend on which example you display.
Keep this step focused on text, tokens, and IDs.

## Step 4

Open `step_04_padding.py` in PyCharm, right-click in the editor, and choose
**Run 'step_04_padding'**. It uses the cached dataset and Python's standard
library, so no extra packages or downloads are needed.

A batch groups examples so a model can process them together. For the usual
rectangular batch of token IDs, every row needs the same number of positions.
This example uses two short SciQ answers with different token counts:

```text
['mesophilic', 'organisms']
['exothermic']
```

We right-pad the shorter answer with a special `<pad>` token. The batch then
looks like this when its IDs are converted back to tokens:

```text
['mesophilic', 'organisms']
['exothermic', '<pad>']
```

The new code starts at `batch_length`. Focus on these lines inside the loop:

```python
padding_count = batch_length - len(sequence)
padded_sequence = sequence + [pad_id] * padding_count
token_mask = [1] * len(sequence) + [0] * padding_count
```

`batch_length` is the length of the longest answer in this batch. Multiplying
`[pad_id]` repeats that padding ID the required number of times; adding the
lists appends those IDs to the answer. No answer tokens are removed.

The token mask records which positions contain real tokens. In this script,
`1` means a real token and `0` means padding:

```text
[1, 1]
[1, 0]
```

Later, attention and loss calculations must explicitly use padding information
to ignore filler positions. Printing a mask does not apply it to a model.
This convention is for our example; when we introduce a framework API, we will
match the meaning of its mask argument. A mask marking padding serves a
different purpose from a causal mask, which we will cover separately.

The script prints a batch shape of `(2, 2)`: two examples with two positions
each. It repeats the familiar Step 3 setup, then appends `<pad>` to the
vocabulary. Existing token IDs keep their values, and `<unk>` remains ID `0`.
Unknown tokens still count as real tokens in the mask. This lesson only
groups and pads answer sequences.

Pause here: change `example_indices` from `[0, 2]` to `[0, 1]` and run again.
Those two answers both have two tokens, so no padding is needed and every mask
value should be `1`.

## Step 5

Open `step_05_embeddings.py` in PyCharm, right-click in the editor, and choose
**Run 'step_05_embeddings'**. This is the first step that uses PyTorch. PyTorch
and NumPy are installed in the project's existing PyCharm environment.
Dependencies and the package index are recorded in `requirements.txt` for
reproducing the setup.
The dataset is still read from the cached ZIP.

A token ID selects a row in an **embedding table**. Each row is a vector: a list
of numbers that the model can use in its calculations. We use 256 numbers per
token, matching the assignment's embedding dimension. The script prints only
the first four numbers of each vector to keep the output readable.

The top of the script repeats the data, vocabulary, and padding work you have
already seen. Focus on the new section starting at `token_ids`:

```python
token_ids = torch.tensor(batch_ids, dtype=torch.long)
embedding = torch.nn.Embedding(
    num_embeddings=len(id_to_token),
    embedding_dim=256,
    padding_idx=pad_id,
)
embedded = embedding(token_ids)
```

A **tensor** is PyTorch's array of numbers. `torch.long` tells it to store the
token IDs as integers. The embedding layer uses each integer to look up a row
in its table. Its values are trainable parameters, so training can adjust them.
They start randomly here and have not yet learned useful word relationships.
The fixed random seed makes this demonstration repeatable in this environment.

The shapes show the new dimension:

```text
Token IDs:       (2, 2)       = 2 examples, 2 positions each
Embedding table: (27413, 256) = 1 row per vocabulary entry, 256 numbers per row
Embedded batch:  (2, 2, 256)  = 2 examples, 2 positions, 256 numbers per position
```

`padding_idx=pad_id` initializes the `<pad>` vector to zeros and prevents that
row from receiving gradients through this embedding lookup. The padding mask
from Step 4 is still needed for later attention and loss calculations.

At this stage, the same token ID always selects the same vector from the same
table, wherever it appears. Training will change the table's values. Positional
information and context-dependent representations will come in later steps.
See the [PyTorch Embedding documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Embedding.html)
for the lookup and padding behavior.

Pause here: change `example_indices` to `[0, 0]` and run again. Both examples
now contain the same answer tokens. Their corresponding vectors should match.
You can also change `preview_size` from `4` to `8` to see more of each vector;
the actual vector length remains 256.

## Step 6

Open `step_06_positions.py` in PyCharm, right-click in the editor, and choose
**Run 'step_06_positions'**. It uses the existing dataset and PyTorch setup;
no extra packages or downloads are needed.

Step 5 gave each token an embedding vector. Every occurrence of the same token
selects the same row from the embedding table. Now we add information about
where that token appears in its sequence:

```text
token embedding + position code = vector carrying token and position information
```

Both vectors have 256 numbers. We add matching entries, so the result still
has 256 numbers. The batch shape remains `(2, 2, 256)`.

The new operation is:

```python
position_codes = make_position_codes(batch_length, embedding_dim)
positioned = embedded + position_codes.unsqueeze(0)
```

`make_position_codes` builds a fixed **sinusoidal positional encoding** using
sine and cosine patterns at different frequencies. It starts counting
positions at `0`, and reuses the same pattern at the same position in every
sequence. These position codes are calculated directly and are not learned
parameters. The token embedding table remains trainable.

You can focus on the addition before studying the trigonometry. The first
four entries of the codes are approximately:

```text
Position 0: [0.0000, 1.0000, 0.0000, 1.0000]
Position 1: [0.8415, 0.5403, 0.8020, 0.5974]
```

At position 0, sine entries are 0 and cosine entries are 1. `unsqueeze(0)`
gives the position table an extra batch dimension of size 1, so PyTorch can
reuse it for every example in the batch.

Adding a position code also makes a zero padding embedding nonzero. This
script multiplies the result by the token mask, keeping real positions and
clearing padding positions back to zero. Attention and loss calculations
will still need their own use of padding information later.

For a direct comparison, the script includes a separate invented sequence:
`["gravity", "gravity"]`. The two occurrences have identical token embeddings,
but adding different position codes gives them different vectors. This probe
does not modify the SciQ data. The final checks should print `True` for equal
base embeddings and `False` for equal vectors after adding position.

This lesson demonstrates position addition directly. The sinusoidal formula
comes from section 3.5 of
[Attention Is All You Need](https://arxiv.org/html/1706.03762v7#S3.SS5).

Pause here: change `probe_count` from `2` to `3` and run again. The third copy
of `gravity` should have the same base embedding and a different position code.
Focus on how adding position changes the vector while keeping its length.

## Step 7

Open `step_07_self_attention.py` in PyCharm, right-click in the editor, and
choose **Run 'step_07_self_attention'**. It uses the existing dataset and
PyTorch installation, so no new packages or downloads are needed.

Self-attention lets each position combine information from positions in the
same sequence. This lesson uses one attention head and the two short answers
from earlier steps, keeping the attention tables small enough to read.

The familiar setup ends at `input_vectors`. The new code makes three
transformed versions of those vectors using trainable `nn.Linear` layers:

- **Queries (Q)** are the vectors used to ask for information at each position.
- **Keys (K)** are the vectors compared with those queries to compute scores.
- **Values (V)** are the information vectors that will be mixed together.

All three come from the same input sequence, which makes this self-attention.
Training will adjust the three transformations. In this demonstration, the
parameters are still randomly initialized.

The calculation has three parts:

```python
scores = queries @ keys.transpose(-2, -1) / math.sqrt(keys.shape[-1])
# Apply the padding mask here, before softmax.
attention_weights = torch.softmax(scores, dim=-1)
attended = attention_weights @ values
```

`@` means matrix multiplication. The first line compares every query with
every key in the same example and scales the resulting scores by the square
root of the key vector's width. `softmax` turns each row of scores into
nonnegative weights that sum to 1. The final line uses those weights to form
a weighted combination of the value vectors.

For example, a weight row `[0.4, 0.6]` would mean:

```text
output vector = 0.4 * first value vector + 0.6 * second value vector
```

Focus on reading one row before studying the full formula. In the printed
table, **rows receive information** and **columns supply value vectors**.
Each label includes a position, such as `0:mesophilic`. Read the first row
across the columns to see how the output at position 0 mixes the values.
The script also prints this mixture as a sentence with its actual weights.

The mask from Step 4 now blocks padded key columns before softmax, so real
tokens give padding a weight of zero. Padded query rows are cleared after
softmax because their outputs are filler. Consequently, real rows sum to 1
and padding rows sum to 0. Each demonstrated sequence has at least one real
token.

The shapes are:

```text
Input vectors:     (2, 2, 256)
Attention weights: (2, 2, 2)   = examples, query positions, key positions
Output vectors:    (2, 2, 256)
```

The output still contains one 256-number vector per position, now formed by
mixing value vectors. The weights describe this mixing with the current
random parameters; training will refine it.

This lesson allows each real position to read all real positions in its
sequence. Causal masking will restrict future positions before we use this
calculation for autoregressive training. Multiple heads will also come in a
later lesson; this single-head example isolates the core calculation.
The formula follows section 3.2.1 of
[Attention Is All You Need](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS1).

Pause here: run the script and inspect the `<pad>` column and row in the
second example. Both should contain zeros. Then change `example_indices`
from `[0, 2]` to `[0, 1]` and run again. Both answers now have two real tokens,
so every row should sum to 1.

## Step 8

Open `step_08_causal_mask.py` in PyCharm, right-click in the editor, and choose
**Run 'step_08_causal_mask'**. The script selects CUDA when it is available
and prints the device and GPU name. Input tensors, position codes, masks,
and layer parameters all use that same device.

The machine has an NVIDIA GeForce RTX 5080. `requirements.txt` now selects
the CUDA 13.2 build of PyTorch 2.15.0 for this GPU. The preceding lessons
also run with this package; their code still selects CPU tensors by default.
This small attention example is for learning the mask. The GPU setup also
prepares us for the larger calculations during training.

The setup was verified by running this lesson on the GPU. Its first lines
should be:

```text
Device: cuda:0
GPU: NVIDIA GeForce RTX 5080
```

In Step 7, a token could read every real position in its sequence. A **causal
mask** restricts position `t` to positions `0` through `t`, including itself.
Later positions are hidden. For a two-token sequence, the allowed positions
are:

```text
                 Read position 0   Read position 1
Query position 0        1                 0
Query position 1        1                 1
```

Here, `1` means allowed and `0` means blocked. The diagonal stays allowed.
This rule lets a decoder use the available prefix while preventing it from
reading later tokens when learning to predict the next one. Shifted inputs
and prediction targets will be introduced separately.

The new mask is the lower triangle of a square matrix:

```python
causal_allowed = torch.ones(
    batch_length, batch_length, dtype=torch.bool, device=device
).tril()
```

The script applies the causal restriction and the padding restriction to
scores **before softmax**. Blocked scores become negative infinity, which
gives them a weight of zero. Padded query outputs are also cleared, as in
Step 7. The masks have different jobs: one blocks future positions, and the
other blocks filler positions.

Compare the attention tables before and after causal masking. Both tables
use the same inputs and the same Q, K, and V parameters; only the allowed
positions change. In the first example, the first row should become `[1, 0]`.
The second row can still read both real positions. Padding columns and rows
stay zero, and real rows still sum to 1. The output shape remains `(2, 2, 256)`.

The final behavior check changes only a later input vector and recomputes
attention with the same layers and masks. It should report that the earlier
output is unchanged (`True`).

This lesson still uses one untrained attention head. The causal restriction
follows the decoder masking described in section 3.1 of
[Attention Is All You Need](https://arxiv.org/html/1706.03762v7#S3.SS1).

Pause here: change `example_indices` from `[0, 2]` to `[0, 1]` and run again.
The second example now has two real tokens. Its first row should still be
`[1, 0]`, because the second token is in the future even though it is real.

## Step 9

Open `step_09_multi_head_attention.py` in PyCharm, right-click in the editor,
and choose **Run 'step_09_multi_head_attention'**. It uses the existing dataset
and CUDA setup and prefers the RTX 5080. No new packages are needed.

Step 8 used one attention head. Now we perform eight attention calculations,
each using its own learned projections. We keep the vector width at 256 and
use eight heads, so each head works with 32 numbers per query, key, and value:

```python
head_width = embedding_dim // num_heads  # 256 // 8 = 32
```

Each head's projections use the full 256-number input. We first project to
256 numbers with each Q, K, and V layer, then reshape those projected numbers
into eight groups of 32. This is equivalent to giving each head its own
projection from 256 input numbers to 32 output numbers.

Every head attends over the same permitted token positions. Its own Q, K,
and V projections can produce a different mixture of information. Training
will refine these projections; the example still starts with random weights.

The new head dimension appears in the shapes:

```text
Input vectors:         (2, 2, 256)
Queries/keys/values:   (2, 8, 2, 32) = examples, heads, positions, head width
Attention weights:    (2, 8, 2, 2)  = examples, heads, query positions, key positions
Head outputs:         (2, 8, 2, 32)
Concatenated outputs: (2, 2, 256)
Final output:         (2, 2, 256)
```

Look at the `reshape` and `transpose` operations around the attention
calculation. They group the projected numbers by head so we can compute
all eight heads together. Each head uses the attention calculation from
Step 8, with scores scaled by `sqrt(32)` because its key vectors have width 32.

The causal triangle and padding mask are shared across the heads. Future
positions and padded keys receive zero weight in every head. Padded query
rows are cleared too. The masks gain a head dimension of size 1, allowing
PyTorch to reuse them for all eight heads.

After attention, we concatenate the eight 32-number results at each position:

```text
8 head outputs of 32 numbers -> join into 256 numbers -> output projection
```

Concatenation places the head results side by side. A learned output
projection then mixes their features, producing another 256-number vector.
The script clears padded positions after this projection as well.
This follows section 3.2.2 of
[Attention Is All You Need](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS2).

The script shows attention tables for `head_to_inspect`, starting at head 0.
Read the second row of the first example to see how that head mixes the two
real tokens. The first row is forced to `[1, 0]` in every head by the causal
mask, because it can read only position 0.

The final checks verify that changing a later input leaves an earlier output
unchanged, and that padded outputs remain zero. Both should report `True`.

Pause here: change `head_to_inspect` from `0` to `1` and run again. Compare
the second row of the first example between the two heads. The weights can
differ while both heads obey the same causal and padding restrictions.
Keep `num_heads = 8` for this step.

## Step 10

Open `step_10_residual.py` in PyCharm, right-click in the editor, and choose
**Run 'step_10_residual'**. It uses the existing dataset and PyTorch setup
and prefers your RTX 5080. No new packages are needed.

A **residual connection**, also called a skip connection, adds a layer's
input to its output. Here, the attention input reaches the addition directly,
alongside the result produced by multi-head attention:

```text
result = input vectors + attention output
```

`input_vectors` already contains token embeddings and positional information.
`attention_output` is the output from Step 9, including its final output
projection. Both tensors have shape `(2, 2, 256)`. We add matching entries,
so the result has that same shape and still contains 256 numbers per token.

Focus on the new addition after the attention calculation. The example
includes a small control for the exercise:

```python
attention_scale = 1.0
residual_vectors = input_vectors + attention_scale * attention_output
```

With the normal value of `1.0`, the full attention output contributes to the
sum. The constant `attention_scale` is a teaching control; it is not a learned
parameter. The addition itself introduces no new trainable parameters.
The attention parameters still start randomly in this example.

Think of the attention branch as producing an update that is added to the
representation already entering the layer. The direct path through the
addition becomes especially useful when we stack layers. The sum changes
the vector's values; each input entry contributes directly to its matching
output entry.

The script prints four entries of one token's input vector, attention
contribution, and resulting sum. These previews let you check the addition
entry by entry. The full vectors remain 256 numbers long.

The padding mask keeps filler positions at zero. The final behavior check
also verifies that changing a later input leaves the earlier result
unchanged, so the residual connection preserves the causal restriction.

The original Transformer combines this residual addition with layer
normalization in `LayerNorm(x + Sublayer(x))`. This lesson isolates the
addition; layer normalization will come next. See section 3.1 of
[Attention Is All You Need](https://arxiv.org/html/1706.03762v7#S3.SS1).

Pause here: change `attention_scale` from `1.0` to `0.0` and run again.
The attention contribution should become all zeros, and the result should
match the input. The script's `Residual equals input` check should then
report `True`. Set the scale back to `1.0` after this experiment.

## Step 11

Open `step_11_layer_norm.py` in PyCharm, right-click in the editor, and choose
**Run 'step_11_layer_norm'**. It uses the existing dataset and PyTorch setup
and prefers your RTX 5080. No new packages are needed.

We now apply **layer normalization** to the residual result from Step 10.
It calculates the mean and variance of each token's 256 values, then centers
and rescales that vector. Each token is normalized independently, using
statistics from its own vector.

Focus on the new layer and its application:

```python
normalization = torch.nn.LayerNorm(embedding_dim).to(device)
normalized_vectors = normalization(residual_vectors)
```

`embedding_dim` is 256, so this layer normalizes the last dimension of our
`(2, 2, 256)` tensor. The result keeps that same shape. Normalization operates
within each token vector and preserves the causal behavior of the preceding
attention calculation.

The calculation first subtracts the vector's mean and divides by an adjusted
standard deviation. PyTorch includes a small `eps` term for numerical
stability. It then applies trainable, per-feature scale and bias parameters.
These start at 1 and 0, respectively. With these initial settings, our
nonconstant token vectors should have approximately:

```text
Mean:               0
Standard deviation: 1
```

The script prints these statistics before and after normalization for one
real token. Statistics use the **full 256 values**, even though the vector
preview displays only four. Its standard deviation uses `correction=0`,
matching the variance convention inside `LayerNorm`.

The learned scale and bias can change during training, so later outputs
may have different means and standard deviations. These normalization
parameters start at fixed values; the embedding and attention parameters
still have their random initialization in this demonstration. See the
[PyTorch LayerNorm documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html)
for the calculation and defaults.

After normalization, the script reapplies the padding mask so filler
positions stay zero even if the normalization bias changes during training.
Its padding and causal behavior checks should both report `True`.

The calculation so far is:

```text
input -> masked multi-head attention -> add input -> layer normalization
```

This implements the attention sublayer's residual addition and normalization
in the order introduced by the original Transformer. The feed-forward
sublayer will come in a later step.

Pause here: change `token_to_inspect` from `0` to `1` and run again. These are
two real positions in the first example. Their vector values differ, but
both should have a mean near 0 and a standard deviation near 1 after
normalization with the initial scale and bias.

## Step 12

Open `step_12_feed_forward.py` in PyCharm, right-click in the editor, and
choose **Run 'step_12_feed_forward'**. It uses the existing dataset and
PyTorch setup and prefers your RTX 5080. No new packages are needed.

The **feed-forward network** applies the same learned transformation
independently at each token position. Its input is the normalized vector
from Step 11, which already carries information from attention.

We use two linear layers with a ReLU activation between them:

```text
256 values -> linear layer -> 1024 values -> ReLU -> linear layer -> 256 values
```

The first linear layer expands the number of features for each token.
We choose `hidden_dim = 1024`, four times our embedding width of 256.
These are additional features for the same position. The example and token
axes stay unchanged.

**ReLU** replaces negative hidden values with zero and leaves positive
values unchanged. This introduces a nonlinear transformation between the
two learned linear layers. ReLU preserves the hidden shape and introduces
no trainable parameters. The second linear layer mixes the activated
features and projects them back to 256 values. Its output can contain
both positive and negative numbers.

The calculation is:

```python
hidden = expand(normalized_vectors)
activated = torch.relu(hidden)
feed_forward_output = project(activated)
```

The script prints the shapes at each stage:

```text
Input:             (2, 2, 256)
Hidden:            (2, 2, 1024)
After ReLU:        (2, 2, 1024)
Feed-forward out:  (2, 2, 256)
```

It also displays a few hidden values immediately before and after ReLU.
Follow the matching entries to see negative values become zero. The final
preview shows the projection back to the original vector width. The two
linear layers still have randomly initialized parameters in this lesson.

Every token uses the same two linear layers. The feed-forward calculation
operates within a position; the contextual information in its input came
from the preceding attention calculation. This is the position-wise
feed-forward network in section 3.3 of
[Attention Is All You Need](https://arxiv.org/html/1706.03762v7#S3.SS3).
See the [PyTorch ReLU documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.ReLU.html)
for the activation's definition.

The script reapplies the padding mask after the final linear layer because
the layer biases can make filler positions nonzero. It checks that the
hidden activations are nonnegative and padded outputs remain zero. It also
changes a later normalized token vector and verifies that the earlier
feed-forward output is unchanged when using the same layers.

This lesson isolates the feed-forward operation. We will reuse residual
addition and normalization around it when assembling a complete block.

Pause here: change `hidden_dim` from `1024` to `512` and run again. The middle
two shapes should become `(2, 2, 512)`, while the final shape remains
`(2, 2, 256)`. Restore `hidden_dim = 1024` afterward.

## Step 13

Open `step_13_transformer_block.py` in PyCharm, right-click in the editor,
and choose **Run 'step_13_transformer_block'**. It uses the existing dataset
and CUDA setup and prefers your RTX 5080. No new packages are needed.

We now group the pieces from the earlier lessons into one reusable **causal
self-attention Transformer block**. Its flow is:

```text
input
  -> masked multi-head attention
  -> add the attention input + layer normalization
  -> feed-forward network
  -> add the feed-forward input + layer normalization
  -> block output
```

The new connection is around the feed-forward network. Its residual input
is the normalized attention result from Step 11. In compact form, leaving
out the padding-mask operations for readability:

```python
h = norm1(x + attention(x))
output = norm2(h + feed_forward(h))
```

Both residual connections add each sublayer's own input to its output.
`norm1` and `norm2` are separate layer-normalization instances. They start
with the same scale and bias values, but their parameters can be learned
independently. The ordering follows the residual and normalization pattern
in section 3.1 of
[Attention Is All You Need](https://arxiv.org/html/1706.03762v7#S3.SS1).

The `CausalTransformerBlock` class groups these trainable layers into a
PyTorch `nn.Module`. Its layers are created once in `__init__`; `forward`
uses those same layers each time the block is called. This makes it a
reusable component whose parameters PyTorch can track for later training.

The usual call looks like this:

```python
block = CausalTransformerBlock(
    embedding_dim=256, num_heads=8, hidden_dim=1024
).to(device)
block_output = block(input_vectors, token_mask)
```

The script also displays intermediate stages so you can follow the batch
through both residual connections and normalizations. The attention input,
attention output, residual sums, normalized states, and final block output
all have shape `(2, 2, 256)`. The feed-forward network still expands to
1024 features internally before returning to 256.

Causal and padding masks remain in place throughout the block. The script
checks that the final shape matches the input shape, padded outputs stay
zero, and changing a later input leaves the earlier block output unchanged.
These checks should report `True`.

This is one reusable block. The parameters are still untrained; model
stacking, token predictions, and training will come in later lessons.
The handout's encoder/decoder and cross-attention wording remains a separate
question about the full model arrangement.

Pause here: change `token_to_inspect` from `0` to `1` and run again. Follow
that token's previews from the input through the attention result, the
feed-forward update, and the final block output. All vectors keep 256
values, while their values change at each stage. With the initial final
normalization parameters, the real token's final mean should be near 0
and its standard deviation near 1.

## Step 14

Open `step_14_token_predictions.py` in PyCharm, right-click in the editor,
and choose **Run 'step_14_token_predictions'**. It reuses the block class
from Step 13, the cached dataset, and the existing CUDA setup. It prefers
your RTX 5080 and needs no new packages.

The block currently produces 256-number vectors. A **vocabulary prediction
head** turns each vector into one score for every token in our vocabulary:

```python
prediction_head = torch.nn.Linear(embedding_dim, len(id_to_token)).to(device)
logits = prediction_head(block_output)
```

These raw scores are called **logits**. We have 27,413 vocabulary entries,
so the new shapes are:

```text
Block output: (2, 2, 256)
Logits:       (2, 2, 27413)
```

The batch still contains two examples with two positions each. The last
dimension now contains a score for each possible next token. The new linear
layer has trainable weights and a bias, just like the earlier linear layers.

For one real position, softmax converts the full vocabulary vector of logits
into probabilities:

```python
selected_logits = logits[example_to_inspect, position_to_inspect]
probabilities = torch.softmax(selected_logits, dim=-1)
```

`dim=-1` refers to the vocabulary axis. The probabilities across **all**
27,413 entries sum to approximately 1. The script then shows only the five
highest-ranked candidate tokens, with their IDs, scores, and probabilities.
Their displayed probabilities represent only part of the full distribution.
The scores and probabilities follow the output projection in section 3.4 of
[Attention Is All You Need](https://arxiv.org/html/1706.03762v7#S3.SS4).

The selected position scores the token **after its visible prefix**. For
example, position 0 in the first sequence can read `['mesophilic']` and
produces scores for the next token. Position 1 can read
`['mesophilic', 'organisms']` and produces scores for continuation after
that prefix. The script prints the visible prefix explicitly. These short
sequences are still a mechanics example; target alignment and training
will come later.

The embedding, block, and prediction head remain untrained. Their current
rankings are random starting behavior. The script displays probabilities
with enough precision to show their small values across this large
vocabulary.

Only real query positions are inspected. Scores at padding positions are
unused; their loss will be ignored when we introduce training. The block
continues to apply its causal and padding masks.

Pause here: change `position_to_inspect` from `0` to `1` and run again.
Read the newly displayed prefix, then compare the ranked candidates.
The full probability sum should remain near 1 even though the scores and
rankings can change.

## Step 15

Open `step_15_training_pairs.py` in PyCharm, right-click in the editor,
and choose **Run 'step_15_training_pairs'**. It uses the existing dataset,
block, and CUDA setup. No new packages are needed.

We now specify the correct next token for each prediction position. To
include both the first answer token and the end of the answer, we add two
special tokens:

- `<bos>` marks the beginning of the sequence and supplies an input position
  from which to predict the first answer token.
- `<eos>` marks the end of the answer. We will teach the model to predict it
  after the final answer token.
- `<pad>` continues to fill unused positions in a batch.

The new tokens are appended to the existing vocabulary, so previous token
IDs keep their values. This makes the vocabulary size 27,415. We insert
the special IDs directly into the sequence.

For the first answer, start with:

```text
Full sequence: [<bos>, mesophilic, organisms, <eos>]
```

The input leaves off the last token, and the targets leave off the first:

```text
Input:        [<bos>,    mesophilic, organisms]
Next targets: [mesophilic, organisms, <eos>]
```

The key operation is the one-position shift:

```python
inputs = full_sequence[:-1]
targets = full_sequence[1:]
```

Read each target as the next token after the visible prefix:

| Position | Visible prefix | Correct next token |
| --- | --- | --- |
| 0 | `<bos>` | `mesophilic` |
| 1 | `<bos> mesophilic` | `organisms` |
| 2 | `<bos> mesophilic organisms` | `<eos>` |

The causal mask lets a position read its prefix while hiding the later
answer tokens already present in the batch. This target shift follows the
offset described in section 3.1 of
[Attention Is All You Need](https://arxiv.org/html/1706.03762v7#S3.SS1).

Shift each complete, unpadded sequence first. Then pad its inputs and
targets to the batch's longest length. For the shorter answer, the aligned
rows become:

```text
Input:        [<bos>,     exothermic, <pad>]
Next targets: [exothermic, <eos>,     <pad>]
Target mask:  [1,          1,         0]
```

The target mask marks real targets with `1` and padding with `0`. The end
marker is a real target. We will use this information to exclude padding
when computing the loss. `<unk>` remains a valid token with ID `0`.

The script displays the aligned rows and connects them to the prediction
head's shapes:

```text
Input IDs:  (2, 3)
Target IDs: (2, 3)
Logits:     (2, 3, 27415)
```

Each logit row has one correct next-token ID at the same example and
position in the target tensor. This lesson builds those pairs; loss
calculation and parameter updates come later.

We still use short answer strings to make the sequence mechanics easy to
inspect. Before actual SciQ question-answer training, we will include the
question and support passage as conditioning context and choose which
positions contribute to the answer loss.

Pause here: change `example_indices` from `[0, 2]` to `[0, 1]` and run again.
Both answers then need three input/target positions, so padding disappears.
The last answer token in each example should still have `<eos>` as its target.

## Step 16

Open `step_16_cross_entropy.py` in PyCharm, right-click in the editor, and
choose **Run 'step_16_cross_entropy'**. It uses the existing dataset, block,
and CUDA setup and prefers your RTX 5080. No new packages are needed.

We can now measure the model's predictions against the next-token targets
from Step 15. **Cross-entropy loss** uses the probability assigned to the
correct target. For one real target, the calculation is:

```text
loss = -log(probability of the correct token)
```

Here, `log` is the natural logarithm. Giving the correct token more
probability reduces its loss. For example:

```text
Correct-token probability 0.50 -> loss about 0.693
Correct-token probability 0.01 -> loss about 4.605
```

PyTorch's cross-entropy function takes the **raw logits** and performs the
log-softmax calculation internally. The targets are the integer next-token
IDs already prepared in Step 15. The new calculation is:

```python
per_token_losses = F.cross_entropy(
    logits.reshape(-1, len(id_to_token)),
    target_ids.reshape(-1),
    ignore_index=pad_id,
    reduction="none",
).reshape_as(target_ids)
```

Reshaping treats each example/position as one prediction row, with the
whole vocabulary along the remaining axis. `reduction="none"` gives us
one loss per target position so we can inspect it. See the
[PyTorch CrossEntropyLoss documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html)
for the raw-logit input and ignored-target behavior.

`ignore_index=pad_id` excludes padding targets. Those rows have stored loss
zero and are left out of the average. The two `<eos>` targets are real
targets and count toward the loss; `<unk>` remains valid as well.

For the default two examples, there are six positions in the padded batch
but only five real targets. The batch loss is therefore:

```python
batch_loss = per_token_losses.sum() / valid_mask.sum()
```

`valid_mask = target_ids != pad_id` marks the included targets. We divide
by five, their count. This gives every real
target token equal weight in the average. Ignoring a target row leaves the
full vocabulary as candidates for the real target rows.

The script displays all the per-token losses and their average. For one
selected real position, it also displays the correct token's probability
and its negative log-probability, checking that this matches that position's
cross-entropy loss.

This step measures the current untrained model. Parameter updates come
later. These short answer-only examples still demonstrate sequence and
loss mechanics; question/context conditioning will be added before actual
SciQ question-answer training.

Pause here: change `position_to_inspect` from `0` to `1` and run again.
The inspected target and its individual loss can change. The average batch
loss should stay the same, because you are inspecting a different row of
the same predictions and targets.

## Note before building the architecture

The handout calls the model "decoder-only," but also asks for encoder-decoder
cross-attention and separate encoder/decoder stacks (2/2, 4/4, and 6/6 blocks).
It also refers to four models after listing three depths. We still need to
settle how these statements map to the full model arrangement and depth
comparisons. Step 13 assembles causal self-attention and feed-forward
components; selecting encoder/decoder stacks and cross-attention remains
separate from this component lesson.

Source handout: `C:/Users/joewe/Downloads/703-hw3.pdf`.
