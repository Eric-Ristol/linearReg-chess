# Learning Chess Piece Values from Scratch

This is a side project in which I combined two university courses: **Problem Solving** (minimax search using alpha-beta pruning) and **Fundamentals of Machine Learning**.

The idea is simple: if a chess engine based on minimax (using alpha-beta pruning) only knows the rules of chess and how to search a move tree, can it figure out how much each piece (`Pawn`, `Knight`, `Bishop`, `Rook`, `Queen`) is worth just by playing games with random values and fitting a linear regression to the results over next generations? Can it beat the standard **Michniewski** piece values?

**Yes, it does.** Starting from completely random values, the bot learns a set of piece values that beats the standard ones. Across 10 openings (playing both colors), it gets up to **13.5/20** at depth 2 and **15.0/20** at depth 3 against the baseline, where 10/20 is break-even.

![Learned piece values](results/convergence_depth_3_small.png) 


## How It Works

The `learning_algorithm.py` learns them from scratch over generations by playing against `base_algorithm.py` by following these steps:

1. **Generation 1. Blind Exploration:**  
   Generates random piece values between `1` and `10,000` (`blind_mutate_piece_values`). Since pure random values are super noisy, Gen 1 runs `FIRST_GEN_MULT` more experiments to give the regression enough data to spot a trend without getting misled.

2. **20-Game Evaluation (`run_experiment.py`):**  
   Each set of piece values plays 20 games against the baseline bot (10 standard chess openings, playing both White and Black) so the score isn't made by luck and gives a clear baseline of 10/20 that is what you get if run the experiment of the `base_algorithm.py` against itself.
3. **Learning Step (`ml_functions.py`):**  
   At the end of each generation, `generation_learning()` normalizes every candidate row to a constant mean ($430$), standardizes the features to zero mean and unit variance, and fits a linear regression gradient descent (`GradientDescent_polinomial`).

   It uses each piece's regression slope (`update_piece_values`) to nudge its value up or down for the next generation depending on whether higher values helped win more games.

4. **Generation 2+. Guided Mutation:**  
   Samples new candidates around the learned piece values (`guided_mutate_piece_values`) within `± std * 1.732 * DECAY`.
5. **Showcase Match:**  
   When training ends, `train_bot.py` writes the final learned `PIECE_VALUES` into `learning_algorithm.py` and launches `main.py` so you can watch the learned bot play against the baseline, it could still lose but if trained enough usually doesn't.


## What I Learned & Bugs I Ran Into

Building this from scratch exposed a bunch of interesting edge cases where search algorithms and ML interact in ways I didn't expect:

### 1. Only relative ratios matter (Row Normalization)

At first, feeding raw random vectors into linear regression worked poorly because the model treated the overall size of the numbers as a feature. Dividing each row by its own mean (`X / np.mean(X, axis=1, keepdims=True) * 430`) forced the regression to only look at the **proportions** between pieces effectively duplicating numerically the equivalent pieces setups.

### 2. Uniform sampling shrinks variance by 42% ($\sqrt{3}$ fix)
In `guided_mutate_piece_values()`, I originally sampled uniformly in `[center - std, center + std]`. However, the standard deviation of a uniform distribution on $[-s, s]$ is $s / \sqrt{3} \approx 0.58s$, which meant the search range was shrinking by 42% every generation even with `DECAY = 1`. Multiplying the spread by $\sqrt{3} \approx 1.732$ preserves the actual standard deviation, and makes the DECAY constant as a real knob to use if I want to make the algorithm converge faster .

### 3. Integer rounding broke scaling
Since only ratios between pieces matter, changing the normalization scale (`* 430` vs `* 1000` vs `* 2000`) should produce the exact same run, just scaled up or down. Instead, `* 100` and `* 430` diverged completely in Generation 2 because `random.randint` rounded differently at smaller scales. Switching to continuous `center + random.uniform(-1, 1) * spread` floats (with a proportional floor `0.0005 * scale`) made every scale behave identically.

### 4. Gen-1 size vs. number of generations tradeoff
If you have a fixed number of experiments you can afford to run, there is a tradeoff between spending more of them on Gen 1 (`FIRST_GEN_MULT`) and saving enough generations for the bot to improve afterward:
- **Too small Gen 1:** With only a few random experiments, the first regression guess depends a lot on luck (at 60 experiments, the learned values can easily vary by around **±68 points** depending on which random numbers you happened to get, vs. **±26** at 300). A lucky or unlucky Gen 1 can send the next few generations in the wrong direction.
- **Too large Gen 1:** Past ~150–200 random experiments, adding more doesn't change the Gen-1 guess much anymore, and it eats into the remaining generations. Gen 1 alone only gives a rough starting point (Gen 2 still only scores **3.6/20** at depth 2 and **3.0/20** at depth 3 even after 300 Gen-1 experiments)—the bot still needs **16–20+ generations** after Gen 1 to climb to its best values. So on a ~500-experiment budget, putting around **150 experiments into Gen 1** and leaving **15–20+ generations** after it is the sweet spot.



## Results Summary

All runs use the exact same **528-experiment** budget (`EXP_PER_GEN = 12`, `DECAY = 1.0`, `SEED = 1000`).

**Sanity check:** `base_algorithm.py` against itself scores exactly **10/20** at depths 2, 3, 4 and 5 (logged in `results/base_vs_base.csv`). The 10 openings × 2 colors setup is perfectly symmetric, so anything above 10/20 is a real improvement over the standard piece values.

| Run | Depth | 1st Gen multiplier | Gen 1 | Exp per gen | Generations | Experiments | Final score |
|---|---|---|---|---|---|---|---|
| `depth_2_small_gen1.csv` | 2 | 5 | 60 | 12 | 40 | **528** | **13.5 / 20** |
| `depth_2_big_gen1.csv` | 2 | 25 | 300 | 12 | 20 | **528** | **13.5 / 20** |
| `depth_3_small_gen1.csv` | 3 | 5 | 60 | 12 | 40 | **528** | **15.0 / 20** |
| `depth_3_big_gen1.csv` | 3 | 25 | 300 | 12 | 20 | **528** | **14.1 / 20** |

### Depth 2 (528-Experiment Budget)

![Comparison on gen 1 size and its final scores and gen 2 learned values](results/comparison.png)
![Learned piece values per generation at depth 2](results/convergence.png)


Both depth-2 runs start from random piece values (2.5/20 in Gen 2) and converge to **13.5/20** with a similar behaviour, its important to consider that the total experiments number of gen 1 is 5x bigger so in this case the smaller generation 1 with less total experiements would converge with less experiments.

### Depth 3 (528-Experiment Budget)

![Comparison of depth_3_small_gen1 and depth_3_big_gen1](results/comparison_depth_3.png)
![Learned piece values per generation at depth 3](results/convergence_depth_3.png)

At depth 3, `depth_3_big_gen1` climbs faster peaking at **16.0/20** before finishing at **14.1/20** at Gen 20, while `depth_3_small_gen1` uses its 20 extra generations  to keep climbing and fully converge to **15.0/20**. This makes me think that in bigger total experiments, `depth_3_big_gen1` would make a better final playing while the `depth_3_small_gen1` would just coverge close to the **15.0/20** that already got.

### Cross-Depth Generalization

To check whether piece values are specific to the depth or if there were a chance they generalized properly on smaller or bigger depths, I tested each run's final learned values at the other search depth against `base_algorithm.py`:

| Learned values from | Trained at | Score at Depth 2 | Score at Depth 3 |
|---|---|---|---|
| `depth_2_big_gen1` (`53, 217, 371, 664, 845`) | Depth 2 | 13.5 / 20 | **8.5 / 20** (4W 9D 7L) |
| `depth_2_small_gen1` (`43, 245, 256, 544, 1063`) | Depth 2 | 13.5 / 20 | **11.5 / 20** (8W 7D 5L) |
| `depth_3_small_gen1` (`22, 199, 292, 549, 1088`) | Depth 3 | **12.0 / 20** (7W 10D 3L) | 15.0 / 20 |
| `depth_3_big_gen1` (`2, 435, 299, 515, 899`) | Depth 3 | **9.5 / 20** (3W 13D 4L) | 14.1 / 20 |

As can be observed there is no value on using piece values from other depths even if they were obtained by training in the same conditions (number of expermients, gen 1 size, decay). So the piece values remain depth-specific, maybe bigger depths or total experiments would reveal the oposite but because of time and compute contraints it doesn't for now.

---

## Project Structure

- `train_bot.py` — Main training loop, it saves learned values to `learning_algorithm.py` and runs a show game(just the same as if you execute main.py)
- `ml_functions.py` - Linear regression related functions and the generation_learning().
- `run_experiment.py` — Runs 20-game matches (10 openings $\times$ 2 colors) between `learning_algorithm.py` and `base_algorithm.py` and logs to `results/experiments_dataset.csv`.
- `plot_convergence.py` — Vibe coded script that rebuilds the depth-2 and depth-3 convergence and comparison plots in `results/` from the CSVs.
- `replicate_results.py` — Fast parallelized vibe coded script to reproduce as fast as possible all the results.
- `learning_algorithm.py` — Alpha-Beta bot whose `PIECE_VALUES` are updated by training.
- `base_algorithm.py` — Baseline Alpha-Beta bot with standard piece values (`100, 320, 330, 500, 900`).
- `main.py` — Pygame GUI to watch or play games configured in `config.json`.

## Running the Project

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Train the bot and launch the final showcase game
python train_bot.py

# Or reproduce all README CSVs (base_vs_base, depth 2, depth 3) and plots in parallel
python replicate_results.py

# Make the learning_algorithm play visual at any time. Important to set up config.json before
python main.py

```
**Acknowledgments:** The base chess engine and Pygame board UI were adapted from my Problem Solving teacher **Lei Kang**'s repository: [leitro/Problem_Solving_Demo_Codes](https://github.com/leitro/Problem_Solving_Demo_Codes).