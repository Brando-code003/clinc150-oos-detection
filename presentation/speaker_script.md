# Speaker script: 6-minute presentation

About 800 words in total, which takes about 6 minutes at a calm pace. Don't read it word for word: learn the **bold** key sentence of each slide, and say the rest in your own words.

---

## Slide 1: Title (10 s)
"Hi, I'm Brandon. My project is about teaching an assistant **when to say 'I don't know'**."

## Slide 2: The problem (50 s)
"A voice assistant supports a fixed list of tasks. Here there are 150, called intents: check my balance, set an alarm, translate a word.

The problem is that a normal classifier **always** picks one of these 150, even when the request has nothing to do with them. For example, 'what's my current electric bill?' is not supported, but the model confidently runs the task `bill_balance`.

**So the goal is: pick the right intent, or refuse the request as out-of-scope, OOS.**

And there are two ways to fail: answering an OOS request, which does the wrong thing, or refusing a supported request, which turns a real user away."

## Slide 3: The data (50 s)
"I used CLINC150, a public benchmark built exactly for this problem. It has 150 intents with 100 training sentences each, plus out-of-scope sentences. OOS is only 1.6% of the training data, but 1,000 of the 5,500 test requests.

**This creates a trap: a model that never refuses already gets 81.8% accuracy, while catching zero OOS requests.**

So accuracy alone is misleading. I always report two numbers: in-scope accuracy, meaning supported requests handled correctly, and OOS recall, meaning the share of OOS requests refused."

## Slide 4: The approach (60 s)
"Every system follows the same pipeline. The sentence is turned into numbers, either with **TF-IDF**, which counts words, or with **MiniLM**, a pretrained model that captures meaning. A logistic regression picks the best of the 150 intents. Then we compute an **OOS score**, and if it's above a threshold, we refuse.

I compared three ways to compute that score: one, the classifier's confidence is low; two, a learned 'OOS' class trained on 250 OOS examples; three, the request is far from the centre of every intent.

**To keep it fair, every method gets the same rule: the threshold is set on validation so that at most 5% of supported requests are refused, and the test set is used only once.**"

## Slide 5: Main result (60 s)
"This is the main result, on the test set. All methods pay the same cost, about 5% of users turned away. What changes is how many OOS requests they catch.

Two clear lessons. First, **meaning beats words**: MiniLM is better than TF-IDF with every rule. Second, **learning what OOS looks like beats just looking at low confidence**.

The best system, MiniLM with an OOS class, catches **870 out of 1,000** OOS requests, compared with 637 for the TF-IDF baseline. A McNemar test shows the differences are statistically significant."

## Slide 6: Why refuse at all? (45 s)
"Is refusing worth it? Without refusal, the same model gets 95.2% on supported requests, but 0% OOS recall, so only 77.9% overall.

**With refusal, we give up 3.7 points on supported requests, and in exchange we correctly refuse 870 unsupported ones.** Overall accuracy goes up to 90.7%.

The curve on the right shows the trade-off: refuse more, and you catch more OOS but lose more real users. The red dot is the threshold chosen on validation, and its 5% budget held on test."

## Slide 7: What still goes wrong (45 s)
"There are three types of errors left. **False acceptances**: OOS requests that sound exactly like a real task, like 'answer the phone' going to `make_call`. **False rejections**: supported requests with typos or unknown names, like 'what *raiting* of gas'. And **wrong intents**: near-synonyms like `change_user_name` versus `change_ai_name`; two thirds of these stay in the right domain."

## Slide 8: Takeaways (35 s)
"To summarize: accuracy alone is misleading; the representation matters most; and learning OOS explicitly works best. **The final system refuses 87% of OOS requests while keeping 91.5% in-scope accuracy.**

The main limitations: I couldn't fine-tune a transformer without a GPU, and validation has only 100 OOS examples. Next steps would be fine-tuning DistilBERT and combining the best two scores."

## Slide 9: Thank you (5 s)
"Thank you, I'm happy to take questions."

---

## Likely questions, with short answers

- **Why choose the threshold on validation and not on test?** If I tuned it on test, I'd be fitting my choice to the final exam, so the test score would look better than it really is. Validation is where I'm allowed to make choices.
- **Why 5%?** It's a business choice: how many real users we accept to turn away. Using the same 5% for every method makes the comparison fair.
- **Why does OOS recall drop from validation (91%) to test (87%)?** Validation has only 100 OOS examples, so one example changes recall by a full point and the estimate is noisy. The test OOS requests are also more varied.
- **What does McNemar compare?** Two systems on the same test requests. It only looks at the requests where exactly one of them is right, and checks whether that split is far from 50/50.
- **Why was MiniLM + OOS class chosen as final?** It had the best AUROC on validation, and I picked it **before** running the test set, so the choice wasn't influenced by test results.
- **Why not just use accuracy?** Because a model that never refuses gets 81.8% while catching zero OOS requests.
