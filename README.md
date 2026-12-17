# Winners-curse-llm


When you try many candidates and keep the one with the best validation score, that
score is biased upward. 

every "model" has the same
   true accuracy, yet the best of many looks much better on validation than it is. 
   
True accuracy of every model is 70%. Validation set: 200 questions. Fresh test set:
2,000 questions.

| Models tried | Winner on validation | Same winner on new data | Gap |
|---:|---:|---:|---:|
| 1 | 0.701 | 0.700 | +0.1 points |
| 10 | 0.747 | 0.700 | +4.7 points |
| 100 | 0.777 | 0.700 | +7.7 points |
| 1,000 | 0.801 | 0.700 | +10.1 points |
| 10,000 | 0.819 | 0.699 | +12.0 points |
| 100,000 | 0.835 | 0.699 | +13.6 points |
| 1,000,000 | 0.848 | 0.699 | +14.9 points |

A single race among 9,000,000 models gave a winner with 0.865 on validation and 0.7025
on fresh data.


LLM prompts

- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- Data: ARC-Easy (four-choice questions only), 600 questions
- Candidates: 100 prompts (10 instructions x 10 suffixes). Same model and task, only the
  wording differs, so their true quality is almost the same.
- Procedure: repeat 300 random splits into validation and test, pick the prompt with the
  best validation accuracy, and record how much better it looks on validation.

**Effect of the validation-set size** (all 100 prompts compete):

| Validation questions | Winner on validation | Winner on test | Average prompt on test | Gap |
|---:|---:|---:|---:|---:|
| 25 | 0.812 | 0.715 | 0.712 | +9.7 points |
| 50 | 0.785 | 0.718 | 0.713 | +6.7 points |
| 100 | 0.767 | 0.720 | 0.713 | +4.7 points |
| 200 | 0.755 | 0.720 | 0.712 | +3.5 points |
| 400 | 0.745 | 0.720 | 0.712 | +2.5 points |

**Effect of the number of prompts tried** (50 validation questions):

| Prompts tried | Winner on validation | Winner on test | Average prompt on test | Gap |
|---:|---:|---:|---:|---:|
| 1 | 0.709 | 0.712 | 0.712 | -0.3 points |
| 2 | 0.729 | 0.716 | 0.712 | +1.4 points |
| 5 | 0.743 | 0.718 | 0.713 | +2.6 points |
| 10 | 0.759 | 0.717 | 0.712 | +4.3 points |
| 25 | 0.774 | 0.716 | 0.713 | +5.8 points |
| 50 | 0.781 | 0.717 | 0.712 | +6.4 points |
| 100 | 0.794 | 0.716 | 0.712 | +7.8 points |

**Reading the tables.**

- The more prompts are tried, the bigger the gap between validation and test (the winner's curse).
- A larger validation set shrinks the gap.
- On held-out questions the winning prompt is less than one point better than the average prompt, so
  most of its apparent advantage on validation is selection noise.

The two tables use different random draws. That is why the 50-question, 100-prompt row
differs slightly between them (+6.7 vs +7.8 points). This is Monte Carlo noise, not a
bug.


![Winner's curse in LLM prompt selection](winners_curse.png)

Left: a bigger validation set means a smaller gap. The gap is the winner's validation score minus its test score, in accuracy points. With 25 validation questions it is about 9.7 points; with 400 it is about 2.5. A small validation set is noisy, so luck decides the winner more often.

Middle: trying more prompts means a bigger gap (the curse). With 1 prompt there is nothing to choose from, so the gap is about zero. With 100 prompts it is about 7.8 points, because the more candidates compete, the more likely one gets lucky on the validation questions. The x-axis is logarithmic.

Right: the winner looks better than it is. Over 300 random splits, the blue bars show the winner's accuracy on validation (spread widely, mostly 75% to 85%). The orange bars show the same winner on the test questions (tight, around 72%). The two should match if validation were a reliable guide, but the blue bars sit well to the right of the orange ones.

In one sentence: the prompt that wins on a small validation set is mostly the lucky one, so its validation score should not be trusted as a forecast of how it will perform on new questions.

LLM experiment: open `winners_curse_LLM.ipynb` in Google Colab, choose a T4 GPU
(Runtime > Change runtime type), and run the cells in order. Run the smoke test
(`main(smoke=True)`) first, then the real run. Progress is cached in
`correct_matrix.npz`, so a disconnect does not lose work.


## Limitations

- One small model (0.5B parameters) and one benchmark (ARC-Easy).
- The 600 questions are reused across all random splits, so the repeats are not
  independent draws from a larger population.
- The prompts are close in true quality by design (same model and task, only the wording
  differs), which makes the selection noise easy to see. Candidates that differ a lot
  would behave differently.
- The numbers show how large the effect is in this setup. They are not an estimate for
  other models, tasks or search procedures.

## Idea

Selecting the best of many noisy candidates is the same problem that affects agentic
search, hyperparameter tuning and benchmark leaderboards. Reducing the noise (more
validation data, cross-validation) or smoothing scores across similar candidates are two
ways to reduce the bias.

