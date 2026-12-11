# Evaluation

## Held-out test split

1,485 texts held out from training (15% split of the 9,897-row training set, same seeds as training).

| | Precision | Recall | F1 |
|---|---|---|---|
| Aggressive | 0.719 | 0.875 | 0.790 |
| Fear | 0.875 | 0.788 | 0.830 |
| Happy | 0.868 | 0.785 | 0.824 |
| Neutral | 0.834 | 0.804 | 0.819 |
| Sad | 0.759 | 0.785 | 0.772 |
| **Overall** | | | **accuracy 0.807, macro F1 0.807** |

The training and test texts are mostly social-media posts and short passages, so this number reflects that kind of text.

## Document-style text

25 hand-written passages in a formal register (letters, reports, notices, complaints, diary entries), 5 per label. These are not from the training data.

| True label | Correct |
|---|---|
| Neutral | 5 / 5 |
| Happy | 4 / 5 |
| Sad | 4 / 5 |
| Aggressive | 2 / 5 (others went to Sad or Neutral) |
| Fear | 0 / 5 (all went to Sad) |
| **Total** | **15 / 25** |

On formal documents the model reliably separates neutral, positive and negative text, but it often confuses the negative emotions with each other, especially fear with sadness. Treat Fear and Aggressive results on formal documents as "negative" rather than as the exact emotion, and look at the full score breakdown.
