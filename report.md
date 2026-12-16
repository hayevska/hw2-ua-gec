# Ukrainian Grammatical Error Correction: report

## Summary

The final model takes a Ukrainian text and returns it without grammar, spelling and punctuation errors, keeping the meaning and style.

I fine-tuned Qwen3-4B with LoRA on Ukrainian texts with corrections and ran two experiments: adding OmniGEC texts from Reddit and Wikipedia to the training data, and a second pass, where the model corrects its own output again. The mean validation F1 grew from 0.3355 to 0.4794, and the Kaggle score from 0.37803 to 0.52567. The model became much more precise, but it still misses more than half of the errors.

## EDA

The train set has 1418 documents from the UA-GEC corpus, and the test set has 170 documents without corrections. The average length in both is 181 words.

Only about 1% of the train documents have no errors. A document has 13 edits on average, and half of them change only punctuation. Still, most of the text should stay unchanged, because there are typically fewer than 6 edits per 100 words and punctuation marks.

101 training examples were longer than the limit of 3072 tokens (to the right of the line in the plot). They hold 22% of all the text, so I did not remove them but split them by paragraphs. Only 8 documents could not be split and were skipped.

![Length of the training examples before the split](report_images/length.png)

## Evaluation

The metric is F1 over single edits, such as an added comma or a replaced word. Precision shows what part of the model's edits is correct, and recall shows what part of the needed edits it found. I used the official code without changes: https://www.kaggle.com/code/robinhad/gec-edit-f1

The test set has texts from both UA-GEC and OmniGEC, so I made two validation sets: 142 random UA-GEC documents (10% of the train set) and 100 OmniGEC texts, 66 from Reddit and 34 from Wikipedia. None of them were used for training.

Models are compared by the mean F1 on the two sets, because the share of each kind of text in the test set is unknown. This rule was fixed before the runs.

I also checked the training data for texts from the test set. There were no full matches, and only 29 documents share short passages with it, so I kept them.

## Baseline

I kept Qwen3-4B-Instruct-2507 from the course example, because it supports Ukrainian and has an open license. A model with 8 billion parameters would not fit on a Kaggle T4 GPU without compression.

The prompt is in Ukrainian and asks the model to correct only errors and keep everything else. The prompt, the decoding settings (greedy, without randomness) and the validation texts are the same for all models, so the comparison is fair.

F1 is 0.3374 on UA-GEC and 0.3336 on Reddit and Wikipedia. The model makes about as many edits as needed, but only one in three is correct, because it often changes things that are not errors. For example, it replaced «обрати» with its synonym «вибрати».

## Fine-tuning

I used LoRA, which keeps the model unchanged and trains only a small addition, an adapter. It does not take up space in the input, as prefix tuning does, and this matters for long documents.

The settings come from the course example: rank 16, alpha 32, dropout 0.05, learning rate 2e-4 and one epoch. They are the same for both adapters, so that only the data changes. The first adapter was trained only on UA-GEC.

On UA-GEC, F1 grew from 0.3374 to 0.5488. Now 72% of the edits are correct instead of 32%, but the model finds only 44% of the needed edits instead of 36%. It is good at punctuation (67% found) and much worse at replacing words (23%).

On Reddit and Wikipedia, F1 fell from 0.3336 to 0.2679. The model became too careful and makes less than a third of the needed number of edits there.

## Two additional experiments

### Adding OmniGEC data

The first adapter worked poorly on Reddit and Wikipedia, so I decided to add such texts to the training data.

Hypothesis: if Reddit and Wikipedia texts are added to the training data, then F1 on these texts will grow and F1 on UA-GEC will not fall, because the model will see a new kind of text while all the UA-GEC data stays in training.

The corrections in these texts are very different. On Reddit they were made by GPT-4o-mini, typically 22 edits per 100 words and punctuation marks. On Wikipedia they were made by people, typically about 3.

![Number of edits per 100 words and punctuation marks](report_images/edit_density.png)

I removed every text that shared eight or more words in a row with the test or validation sets. Then I took 1276 random texts, as many as there are UA-GEC training documents, so that neither corpus dominates.

On Reddit and Wikipedia, F1 grew from 0.2679 to 0.4290, and on UA-GEC it fell from 0.5488 to 0.5284. The mean grew from 0.4083 to 0.4787.

Almost all of the gain comes from Reddit, where F1 grew from 0.2880 to 0.4549. On Wikipedia it stayed at about 0.07. There are only 60 needed edits there, and some of them improve the style, such as «гаджет» (gadget) replaced with «пристрій» (device), which the model cannot guess.

The model also learned unwanted habits from Reddit. In «Так, розумію про що ви» ("Yes, understand what you mean") it added the missing comma but also the word «я» ("I"), as the reference does. It also often joins several lines into one.

The hypothesis was confirmed only in part: the extra data helped a lot on Reddit, but the result on UA-GEC became slightly worse. The model copies the style of the corrections, so their quality matters, not only their number.

### Second pass

Here I wanted to improve the result without new training. If a model corrects too much, its suspicious answers can be dropped. If it corrects too little, it can read the text again. Precision of both adapters is much higher than recall, by 35 and 26 points on average, which means they correct too little. So I chose the second pass and tested it on the better adapter.

![Precision and recall on the validation sets](report_images/precision_recall.png)

Hypothesis: if the fine-tuned model processes its own corrected text again, then recall will grow more than precision falls and F1 will increase, because the model will be able to find errors that it missed in the first pass.

On UA-GEC, F1 grew from 0.5284 to 0.5309, and on Reddit and Wikipedia it fell from 0.4290 to 0.4280. The mean grew from 0.4787 to 0.4794. Only 7 of 142 and 6 of 100 documents changed.

The hypothesis was confirmed only on UA-GEC, and the gain is so small that it may be random. It seems that the model does not see the missed text as errors, so reading it again does not help.

## Results

| Model | F1, UA-GEC | F1, Reddit and Wikipedia | Mean F1 | Kaggle |
|---|---|---|---|---|
| Baseline | 0.3374 | 0.3336 | 0.3355 | 0.37803 |
| Fine-tuned on UA-GEC | 0.5488 | 0.2679 | 0.4083 | 0.52694 |
| Fine-tuned on UA-GEC and OmniGEC | 0.5284 | 0.4290 | 0.4787 | 0.52472 |
| Fine-tuned on UA-GEC and OmniGEC, second pass | 0.5309 | 0.4280 | 0.4794 | 0.52567 |

![Kaggle scores](kaggle_score.png)

| Model | Precision, UA-GEC | Recall, UA-GEC | Precision, Reddit and Wikipedia | Recall, Reddit and Wikipedia |
|---|---|---|---|---|
| Baseline | 0.3204 | 0.3564 | 0.3585 | 0.3119 |
| Fine-tuned on UA-GEC | 0.7181 | 0.4440 | 0.5972 | 0.1727 |
| Fine-tuned on UA-GEC and OmniGEC | 0.7412 | 0.4105 | 0.5491 | 0.3521 |
| Fine-tuned on UA-GEC and OmniGEC, second pass | 0.7394 | 0.4141 | 0.5456 | 0.3521 |

By the selection rule, the final model is the one trained on UA-GEC and OmniGEC with the second pass.

On Kaggle, the adapter trained only on UA-GEC scored slightly higher, 0.52694 against 0.52567. The public part of the test set may have more texts similar to UA-GEC. I did not change my choice, because this score uses only a part of the test set and the difference is small.

Fine-tuning itself helped the most: now most of the edits are correct. The main problem is still low recall, especially for replaced words. Each model was trained only once and the validation sets are small, so very small differences may be random. Next, I would look for more texts corrected by people and not by another model.
