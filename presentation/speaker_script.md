# Speaker script: 6-minute presentation

About 750 words, which takes about 6 minutes at a calm pace. Learn the **bold** sentence of each slide; say the rest in your own words. Times are a guide.

---

**Title (5 s)**
"Hi, I'm Brandon. My project is about teaching a chatbot **when to say 'I don't know'**."

**1. Why this project? (35 s)**
"A chatbot supports a fixed list of tasks, here 150, called intents. The problem is that a normal classifier **always** picks one of them, even for requests it was never built for. For example, 'what's my current electric bill?' isn't supported, but the model confidently runs `bill_balance`. **So my goal is: pick the right intent, or refuse the request as out-of-scope.**"

**2. Practical use (30 s)**
"This matters for any real assistant. A banking chatbot should refuse and hand over to a human instead of doing the wrong thing. A voice assistant should say 'I can't help with that' instead of making the wrong payment. And refused requests show what users want that the system can't do yet. **There are two ways to fail: answering an out-of-scope request, or refusing a real user.**"

**3. Dataset (35 s)**
"I used CLINC150, a public benchmark built for exactly this. It has 150 intents with 100 training sentences each, plus out-of-scope sentences: only 1.6% of training, but 18% of the test set. **This creates a trap: a model that never refuses already gets 81.8% accuracy while catching zero out-of-scope requests.** So accuracy alone is misleading."

**4. Baseline (30 s)**
"My baseline is TF-IDF with logistic regression. TF-IDF turns a sentence into numbers based on its words, giving more weight to rare, informative words like 'balance'. Logistic regression then picks the most likely intent. **It reaches 90.8% on supported validation requests**, far above the 0.7% of always guessing the same intent."

**5. Models: words vs meaning (30 s)**
"The stronger model is MiniLM, a pretrained transformer that turns each sentence into 384 numbers capturing its **meaning**. 'What's my balance' and 'how much money do I have' share no words, but MiniLM sees they're similar. **I keep the same logistic regression, so only the representation changes**, and accuracy goes from 90.8 to 95.6%."

**6. Models: how it refuses (40 s)**
"Every system follows this pipeline. After picking the best intent, we compute an out-of-scope score, and if it's above a threshold, we refuse. I compared three ways to compute the score: M1, the model is unsure; M2, a learned 'out-of-scope' class trained on 250 examples; and M3, the request is far from every intent's centre. **That gives a fair grid: two representations times three refusal rules.**"

**7. Evaluation metrics (35 s)**
"I measure in-scope accuracy, where a refusal counts as an error; out-of-scope recall, the share of OOS requests refused; the false-rejection rate; and AUROC. **To keep it fair, every threshold is set on validation so that at most 5% of real users are refused, and the test set is used only once.** I also check significance with bootstrap intervals and McNemar tests."

**8. Results (40 s)**
"Here are the test results. All methods pay the same cost, about 5% of users refused. **Two lessons: meaning beats words, since MiniLM wins with every rule; and learning what out-of-scope looks like beats just looking at low confidence.** The best system catches 870 out of 1,000 out-of-scope requests, against 637 for the baseline, and the difference is statistically significant."

**9. Is refusing worth it? (30 s)**
"Without refusal, the same model gets 95.2% on supported requests but 0% out-of-scope recall. **With refusal, we lose 3.7 points on supported requests, and in exchange we correctly refuse 870 unsupported ones**, so overall accuracy rises from 77.9 to 90.7%. The curve shows the trade-off; the red dot is the threshold chosen on validation."

**10. Error analysis (30 s)**
"Three errors remain. **False acceptances**: out-of-scope requests that sound like a real task, like 'answer the phone'. **False rejections**: typos or unknown names, like 'raiting' of gas. **Wrong intents**: near-synonyms like changing the user's name versus the assistant's name."

**11. Conclusion (25 s)**
"To conclude: accuracy alone is misleading, meaning beats words, and learning out-of-scope explicitly works best. **The final system refuses 87% of out-of-scope requests while keeping 91.5% in-scope accuracy.** Limitations: no fine-tuned transformer without a GPU, and only 100 out-of-scope validation examples. Next, I'd fine-tune DistilBERT."

**Thank you (5 s)**
"Thank you, I'm happy to take questions."

---

## Likely questions (2 minutes of Q&A)

- **Why set the threshold on validation, not test?** If I tuned on test, I'd fit my choice to the final exam and the score would look better than it is. Validation is where choices are allowed.
- **Why 5%?** It's a business choice: how many real users we accept to turn away. The same 5% for every method keeps the comparison fair.
- **Why does OOS recall drop from validation (91%) to test (87%)?** Validation has only 100 OOS examples, so one example moves recall by a full point; the test OOS requests are also more varied.
- **What does McNemar compare?** Two systems on the same test requests, looking only at requests where exactly one of them is right, and checking whether that split is far from 50/50.
- **Why was MiniLM + OOS class chosen?** Best validation AUROC, and it was chosen **before** the test run.
- **Why not fine-tune a transformer?** No GPU; the frozen MiniLM was the CPU fallback planned in the proposal.
