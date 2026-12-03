# LinkedIn post (draft, 2026-12-03) — post after the Medium article and GitHub repo are live, then add their links

I spent five weeks trying to make an AI coding agent fix more real bugs, in Google's Gemma 4 Kaggle competition
(7,200 teams). Almost nothing I tried beat the noise. That turned out to be the most useful result.

The setup: Google's Gemma 4 model inside a fixed program that lets it read code, run commands and submit a fix. You
can only change its settings, its tools, and add a small trained add-on (a LoRA).

What I did differently: before every experiment, I wrote down what would count as a pass. Then I measured how much
the score moves when nothing changes at all. Answer: 3 bugs out of 30. Most "improvements" are smaller than that.

Three things I learned:

1. The changes that held up didn't make the agent smarter. They removed failures: crashes from running out of memory
   (1-4 per run down to 0), runs that ended without any edit, and a hidden 14% slowdown from an add-on that did
   nothing.
2. Fine-tuning the small model on the big model's successful runs (exact format, Google's recipe, ₹217 of GPU time)
   made it 2.2× slower per step, and 6 of 8 test runs ran out of time. More careful engineering didn't fix too little
   data.
3. The small model could solve 10 different bugs across five runs, but only about 4 in any one run. Its limit seems
   to be telling a right fix from a wrong one, not producing one.

Final result: 0.15 on the hidden test set, about 2,200th of 7,200 teams. The first-place team showed the grader itself
could be fooled into passing unfixed bugs, which says a lot about how hard it is to measure coding agents at all.

Full write-up (with every number traced to the experiment logs): [Medium link]
Code and analysis: [GitHub link]

#AI #MachineLearning #LLM #AIAgents #Gemma #Kaggle
