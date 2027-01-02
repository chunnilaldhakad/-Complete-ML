# Complete ML

Small, sequential Python machine-learning lessons.

## Run the first lesson

```bash
python -m pip install -r requirements.txt
python lessons/01_pandas_basics.py
```

## Lesson 1: pandas basics

1. Import pandas with the short alias `pd`.
2. Store study hours and scores in a dictionary of equal-length lists.
3. Create a table with `pd.DataFrame(data)` and preview it with `.head()`.
4. Inspect `(rows, columns)` with `.shape`.
5. Retrieve column names as a Python list with `.columns.tolist()`.
6. Inspect the type of data in each column with `.dtypes`.

7. Select a column as a pandas Series with `students["score"]`.

8. Filter rows using `.loc[...]` and a Boolean condition.

9. Sort rows by score with `.sort_values("score", ascending=False)`.

The three rows are synthetic practice data, not evidence of real-world predictive accuracy.

## Lesson 2: data cleaning

Run `python lessons/02_data_cleaning.py` after installing dependencies.

10. Create practice rows with missing scores and one duplicate row.

11. Count missing entries per column with `raw.isna().sum()`.

12. Use `fillna()` with the observed median while preserving the raw data.

13. Identify repeated rows using `raw.duplicated()` and count them.

14. Keep only one copy of each row with `.drop_duplicates()`.

15. Assert that cleaned rows contain no missing values or duplicates.

## Lesson 3: grouping and CSV

Run `python lessons/03_grouping_csv.py` after installing dependencies.

16. Count records in each section with `groupby("section").size()`.
17. Calculate average scores per section with `groupby("section")["score"].mean()`.
18. Export to CSV without an index and read it back with `pd.read_csv()`.
   A temporary directory prevents leftover data files.

## Lesson 4: NumPy basics

Run `python lessons/04_numpy_basics.py` after installing dependencies.

19. Build and print a one-dimensional array using `np.array()`.
20. Inspect its shape and number of dimensions with `.shape` and `.ndim`.
21. Multiply all array values by two using vectorized arithmetic.

22. Add a scalar to each element using vectorized `numbers + 1`.
23. Use zero-based indexing `numbers[0]` and exclusive-end slices `numbers[1:3]`.
24. Compute mean, median, and population standard deviation with NumPy.

## Lesson 5: NumPy matrices and broadcasting

Run `python lessons/05_numpy_matrices.py` after installing dependencies.

25. Create a two-dimensional NumPy array and inspect its (rows, columns) shape.
26. Sum columns with `axis=0` and rows with `axis=1`.
27. Broadcast a one-dimensional array of offsets across each matrix row.

## Lesson 6: NumPy comparisons and Boolean masks

Run `python lessons/06_numpy_masks.py` after installing dependencies.

28. Compare each score with a threshold to create a Boolean mask.
29. Use the mask to select only passing scores.
30. Use `np.where()` to label each score as pass or retry.

## Lesson 7: Matplotlib line plot

Run `python lessons/07_matplotlib_basics.py` after installing dependencies.

31. Plot synthetic study hours against exam scores with `ax.plot()`.
32. Label the horizontal and vertical axes using Matplotlib.
33. Add a title and save the chart to `plots/study_scores.png`.
    The generated `plots/` directory is ignored by Git.

## Lesson 8: Matplotlib scatter plot and EDA

Run `python lessons/08_scatter_eda.py` after installing dependencies.

34. Plot five synthetic study-hour and score pairs with `ax.scatter()`.
35. Label the points and display a legend using `ax.legend()`.
36. Calculate Pearson correlation with `np.corrcoef()` as a descriptive EDA check.

A labeled scatter chart is saved to `plots/study_scatter.png` (ignored by Git).
This tiny synthetic correlation is not evidence of predictive accuracy or generalization.

## Lessons 9–14: from distributions to model evaluation

Run each example from the repository root with `python lessons/<filename>`.

| Steps | Filename | What to look for |
| --- | --- | --- |
| 37–42 | `09_score_distributions.py` | Compare two histogram bin widths and read the fraction scoring at most 70 from an ECDF. Charts are saved in `plots/`. |
| 43–47 | `10_robust_summaries.py` | Compare changes in mean and median after adding one low score. |
| 48–52 | `11_holdout_baseline.py` | Fit a constant on training labels and score it on held-out rows. |
| 53–58 | `12_fit_a_line.py` | Derive the slope and intercept, then inspect the training residuals. |
| 59–64 | `13_regression_metrics.py` | Compare bias, MAE, MSE, RMSE and R squared on the same predictions. |
| 65–68 | `14_cross_validation.py` | Refit a baseline per fold and pool out-of-fold absolute errors. |

**Practice (step 69).** Change the largest prediction in lesson 13 from 86 to 92. Predict how MAE and RMSE will change, then update the expected metric values and run the example. Why does squaring an error make a large miss more influential?

## Lesson 15: comparing regressors on shared folds (steps 70–80)

Run `python lessons/15_compare_regressors.py`. Each synthetic record receives two held-out predictions, one from a training-mean baseline and one from a fitted line. Compare their errors on the same rows before fitting the final line on all ten observations.

**Practice.** For the 10-hour record, use the printed predictions and observed score to calculate each model's absolute error. Explain how the line can lower the overall MAE while missing this particular score by more than 26 points. Check whether 10 hours falls inside the training range for its fold.

## Lesson 16: evaluating pass/fail predictions (steps 81–84)

Run `python lessons/16_pass_fail.py`. A forecast of 60 or higher predicts a pass. The observed exam mark supplies the actual label. Read down the “predicted pass” column to find the two correct pass predictions and the one false positive.

**Threshold exercise.** Keep the actual pass mark at 60 and change only the forecast cutoff to 58. Trace the student with forecast 58 and actual mark 63. That student moves from false negative to true positive. Predict the new matrix before adjusting the expected counts and running the example again.

Step 84 uses the matrix to calculate pass-class precision and recall.

## Lesson 17: learning a pass probability (steps 85–96)

Run `python lessons/17_logistic_regression.py`. Fit logistic regression to eight synthetic training records, then evaluate four separate students. The constant baseline assigns the training pass rate of 0.625 to each student.

**Practice.** The fitted model gives the 5.5-hour student about a 0.93 chance of passing, but the observed outcome is fail. Calculate the probability each model assigned to the observed outcome. Take its negative natural logarithm. Which model incurs the larger loss on this row, and how does it affect the four-row average?

Steps 94–96 show how an L2 penalty changes the slope and the predicted pass probability at 5.5 hours.

## Lesson 18: decision trees of depths one and two (steps 97–106)

Run `python lessons/18_decision_stump.py`. The tree tries midpoints between consecutive training values and picks the cutoff with the lowest weighted Gini impurity. Each leaf predicts its majority class.

**Practice.** Compare cutoffs of 2.5 and 4.5 hours. Both produce one pure leaf. Count the records in each leaf, compute the weighted impurities, and explain why 4.5 wins. Then trace the two incorrect held-out predictions through the chosen split.

Steps 103–106 grow a second split within the mixed branch and compare errors at both depths.

## Lesson 19: bagging decision stumps (steps 107–121)

Run `python lessons/19_bagged_stumps.py`. Train 21 one-split trees on bootstrap samples of eight synthetic students. Repeated draws give some students more influence on a split. An omitted student can receive an out-of-bag vote from that tree.

**Practice.** At 3.5 study hours, eight trees vote pass and thirteen vote fail. Print the cutoffs and sampled IDs of a tree on each side of the vote. Trace how each routes the student. Compare the five-vote margin with the actual outcome. A vote margin measures agreement among trees trained on overlapping data.

Steps 118–121 sample split features and measure permutation importance on the held-out records.

## Lesson 20: gradient boosting for numeric scores (steps 122–133)

Run `python lessons/20_gradient_boosting.py`. Start with the training mean, fit a one-split tree to the residuals, and add half of each predicted correction. Each subsequent tree learns from the errors left by the preceding trees. Evaluate the four-stage model on separate synthetic records using mean absolute error.

**Practice.** Trace the prediction for 3.5 hours. The first split sends equality to the left leaf, whose correction is −17 points. Starting at 65 with a learning rate of 0.5, you get 56.5 after one tree. Use the stored stumps to trace the next three updates, then check your result with `predict(3.5, stumps)`.

Steps 131–133 choose the boosting stage by validation MAE and evaluate the selected stage on a separate test set.

## Lesson 21: k-nearest neighbors regression (steps 134–139)

Run `python lessons/21_knn_regression.py`. Use study hours and practice counts to find similar students. Scale distances using the training rows, average the nearest scores, and select the neighborhood size by validation error.

**Practice.** For the query (6 hours, 35 questions), compare the records (2, 35) and (5, 40). Calculate their raw distances, then divide each coordinate difference by its training standard deviation before recalculating. Explain why a different student becomes the nearest neighbor. Try predicting with all eight neighbors and compare the result with the training-mean baseline.

## Lesson 22: k-means clustering (steps 140–158)

Run `python lessons/22_kmeans.py`. Group six synthetic study sessions by reading hours and problem-solving hours. Assign each session to its nearest center, average the coordinates in each group, and repeat until memberships stabilize.

**Practice.** The session (2, 1) starts as center 1. After the first update the centers are (1, 1.5) and (5.25, 5). Compare the squared distances from (2, 1) to these new centers to explain why it joins cluster 0. Then use the final centers to check the reported inertia (the sum of squared distances within clusters).

Run `python lessons/22_kmeans.py` to compare different starts, inertia and mean silhouette. The six-session example has its largest inertia drop from one to two centers. Compare the silhouettes for two and three centers before choosing a grouping.

**Exercise.** In the three-cluster fit, find a session with no other member in its cluster. Its distance to its own center is zero. Explain why the example assigns it a silhouette of zero anyway. A singleton contributes zero inertia, but there is no second member from which to measure within-group cohesion.

**Practice with feature weights.** In the four-session rectangle at the end of the script, multiply solving hours by a positive weight `w` before fitting. The horizontal span is 4 and the vertical span becomes `2w`. Predict when the best two-cluster split changes direction. Test `w = 1, 2, 3` with `best_restart`. At `w = 2` the rectangle is square, so splitting by reading or by solving gives the same inertia. Compare memberships and inertia to see which tied solution the implementation returns.

**Step 158 · How far does an outlier pull the center?** Run `python -i lessons/22_kmeans.py`, then add one unusually long reading session and refit with the same two clusters.

```python
extra_session = (10, 6)
new_centers, new_labels = best_restart(sessions + [extra_session], 2)
print(centers[labels[-1]], "->", new_centers[new_labels[-1]])
```

The three original sessions in the higher-hours cluster stay together. Their reading hours sum to 19, so adding 10 hours moves the reading coordinate from 19/3 (6.33) to 29/4 (7.25). The solving coordinate moves from 19/3 to 25/4 (6.25). With the original memberships fixed, the new center moves one quarter of the way from the old center toward the added point.

## Lesson 23: k-medoids and representative study sessions (steps 159–167)

Run `python lessons/23_kmedoids.py`. A medoid is an observed session that minimizes the sum of distances to the sessions in its group. For this six-session dataset, you can check all 15 pairs to find the two representatives with the smallest total assignment distance.

**Practice.** The fitted representatives are (1, 1) and (6, 6). For the held-out sessions (2, 2), (7, 7) and (10, 6), calculate the distance to the closer representative. The first two distances are both √2 hours. The third is 4 hours, even though the mean across the three is only about 2.28 hours. Which feature accounts for the entire distance in that third session?

## Lesson 24 · Forecast a weekly quiz score

At the start of each Friday quiz, predict one learner's score in points out of 100. Each synthetic row represents one week. The learner's practice hours and number of completed exercises are known before the quiz. The quiz score becomes available after grading and serves as the target.

**Exercise.** Could the number of wrong answers on Friday's quiz be a feature? It is only available after the prediction deadline and would leak information about the target. Last week's graded score would be available in time.

Evaluate forecasts in chronological order. Use the earliest weeks to fit a constant baseline, compare later models on validation weeks using mean absolute error in score points, and reserve the final weeks for the chosen model.

**Use the fitted forecast.** From the repository root run `python -i lessons/24_quiz_forecast.py`. The script compares the constant baseline, practice hours and exercise count on weeks 7–9, then evaluates the selected rule on weeks 10–12.

For a new week with four practice hours and 16 completed exercises, enter `round(selected_forecast(practice_hours=4, exercises=16), 2)` before the learner takes the quiz. Record the forecast. Once the quiz is graded, compute the absolute difference in score points to monitor how the rule performs on later weeks.

## Lesson 25 · A neural network forward pass

Run `python lessons/25_neural_forward_pass.py`. This example takes the two pre-quiz inputs from lesson 24 and traces them through one hidden neuron and a linear output. The weights are hand-picked for arithmetic practice.

**Exercise.** Keep practice time fixed at four hours. Before running the script interactively, predict the outputs for 4, 8 and 12 exercises. The hidden input reaches zero at 8 exercises. Below that threshold ReLU returns zero, so the forecast stays at 60. Above it, each additional exercise adds 20 × 0.5 / 16 = 0.625 score points. Check your answers with `[predict_score(4, n) for n in (4, 8, 12)]` after running `python -i lessons/25_neural_forward_pass.py`.

**Training exercise (steps 181–191).** Run the lesson again to trace a gradient update using the grade from week 6. Its hidden activation is 0.25 and the initial prediction is 65 against an observed 74. With half-squared loss, the output-weight gradient is (65 − 74) × 0.25 = −2.25.

What learning rate closes the nine-point gap in one step when only this weight changes? A rate of 16 adds 36 to the weight, raising the forecast by 36 × 0.25 = 9 points. In general, for one example with nonzero activation h and fixed bias, the residual after a step is the old residual times (1 − rate × h²). This explains why the same rate can behave differently on another example.

**Hidden-layer exercise (steps 192–194).** For the five-hour, 18-exercise week, run `python -i lessons/25_neural_forward_pass.py`. Trace the gradient through ReLU to the two incoming weights. The scaled inputs are 1.25 and 1.125, so a small change in the hours weight has the larger effect on this week's loss.

Check the gradient for the hours weight numerically. Adding `shift` to that weight adds `shift * (hours / 4)` to the hidden preactivation. Keep every other parameter fixed.

```python
hours, exercises, observed = practice_week
z = preactivation(hours, exercises)
def shifted_loss(shift):
    activation = max(0.0, z + shift * (hours / 4))
    return loss(60 + initial_weight * activation, observed)

step = 0.0001
print((shifted_loss(step) - shifted_loss(-step)) / (2 * step))
```

The result should be close to −231.25. Both perturbations keep this neuron active. At the ReLU threshold a central difference crosses two regions with different slopes.

**Step 195 · Update both layers from one forward pass.** Run `python -i lessons/25_neural_forward_pass.py`, then try the example below. Cache the original activation and prediction so every gradient describes the same network. Keep the two biases fixed to isolate the effect of changing the three weights.

```python
hours, exercises, observed = practice_week
x_hours, x_exercises = hours / 4, exercises / 16
z = preactivation(hours, exercises)
h = max(0.0, z)
prediction = 60 + initial_weight * h
residual = prediction - observed

# Cache both derivatives before changing either layer.
output_grad = residual * h
delta = residual * initial_weight * float(z > 0)
rate = 0.0005
hours_weight = 0.5 - rate * delta * x_hours
exercises_weight = 0.5 - rate * delta * x_exercises
output_weight = initial_weight - rate * output_grad

new_z = hours_weight * x_hours + exercises_weight * x_exercises - 0.75
new_prediction = 60 + output_weight * max(0.0, new_z)
print(round(loss(prediction, observed), 2), round(loss(new_prediction, observed), 2))
```

The output-weight gradient uses the original activation. The hidden gradients use the original output weight. Compare the two losses to see how the simultaneous step changes the fit on this training week.

## Lesson 26 · Train across weeks and select an epoch (steps 196–217)

Run `python -i lessons/26_quiz_epochs.py`. Training cycles through the first six synthetic weeks. The next three select an epoch, and the last three measure its forecast error in quiz-score points.

**Exercise.** For week 3, compare `forward(initial, 3, 12)` with `forward(one_epoch, 3, 12)`. Initially its hidden input is exactly zero and the update rule gives that week a zero gradient. Why can its prediction still change? Active weeks update the same two incoming weights, which can move week 3 across the ReLU threshold. The returned pair gives the activation and predicted score.

**Exercise · Where does the slope change?** Hold practice time at four hours. The first ReLU becomes positive above eight exercises, and the second above sixteen. Predict how much the two-unit forecast rises from 8 to 16 exercises and from 16 to 24, then check with `[two_unit_score(4, n) for n in (8, 16, 24)]`.

The first eight extra exercises add 5 score points. The next eight add 2.5 because both units are active: their output weights sum to 20 − 10, and each activation rises by 1/32 per extra exercise. These hand-picked weights illustrate a change in slope.

**Exercise · Which weeks teach the second output weight?** Run `python -i lessons/26_quiz_epochs.py` and inspect `[hidden_features(h, n)[1] for h, n, _ in train]`. Only week 4 activates the later unit. Its activation is 0.1875, so its residual contributes 0.1875 times that residual to the gradient for the second coefficient. The batch update divides this contribution by six, the number of training weeks. Explain why collecting examples above the second threshold would give this coefficient more training signal.

**Exercise · Why do the two units move in opposite directions?** Run `python -i lessons/26_quiz_epochs.py`. For week 4, inspect `incoming_gradients(train[3], starting_outputs, (initial, initial))`. Both units are active and the score is underpredicted. The early unit contributes positively to the forecast and the late unit contributes negatively. Predict the sign of each hours-weight update before inspecting the gradients. Gradient descent increases the early hours weight and decreases the late one, so both changes raise this forecast.

The final experiment fixes the fitted output coefficients, adjusts the incoming weights using training weeks only, then compares the two versions on the same three validation weeks. 

## Lesson 27 · Neural-network initialization (steps 218–232)

Run `python -i lessons/27_initialization.py`. Compare the two activation counts printed for each seed with its error on the three validation weeks.

**Exercise.** Inspect `initialize(4)`. Both neurons start with negative incoming weights and zero bias. All training inputs are positive, so every hidden activation is zero. Trace one update, then check whether `train_network(initialize(4)) == initialize(4)`. With the output bias fixed at 60, the forecast stays at 60 on the three validation examples. Use their scores (66, 82 and 60) to calculate that run's mean absolute error by hand.

**Exercise · Can a neuron learn while its input is negative?** Isolate one quiz-score neuron with preactivation `z = -2`, output weight 10 and output bias 60. The observed score is 66. Predict what happens to the loss if you increase `z` slightly. Try ordinary ReLU first, then give the negative side a slope of 0.1.

```python
from math import isclose

def loss(z, slope):
    hidden = z if z >= 0 else slope * z
    prediction = 60 + 10 * hidden
    return 0.5 * (prediction - 66) ** 2

z = -2.0
epsilon = 1e-5
for slope in (0.0, 0.1):
    residual = (60 + 10 * slope * z) - 66
    gradient = residual * 10 * slope
    measured = (loss(z + epsilon, slope) - loss(z - epsilon, slope)) / (2 * epsilon)
    assert isclose(gradient, measured, abs_tol=1e-7)
    print(slope, gradient)
```

Ordinary ReLU gives a zero gradient here. With leaky ReLU the prediction is 58, so the residual is −8. Multiplying by the output weight (10) and the negative-side slope (0.1) gives a gradient of −8 with respect to `z`. A small gradient-descent step therefore increases `z` and moves the prediction toward 66. The assertion checks this derivative by evaluating the loss on either side of −2.

## Lesson 28 · Classify quiz scores with a softmax output layer (steps 233–253)

Run `python -i lessons/28_quiz_softmax.py` to fit a three-band classifier on the six training weeks. The hidden features stay fixed while each band learns its own output weights. The training cross-entropy falls from 1.099 to 0.390.

**Exercise · How confident is each held-out prediction?** In the same Python session, compare the predicted band, its probability and the observed band for the three validation weeks from lesson 27.

```python
validation = [(3, 11, 66), (5, 20, 82), (2, 9, 60)]
correct = 0
for hours, exercises, score in validation:
    probs = softmax(logits(weights, features(hours, exercises)))
    predicted = max(range(len(bands)), key=probs.__getitem__)
    correct += predicted == target(score)
    print(bands[predicted], round(probs[predicted], 3), bands[target(score)])
print(correct, "of", len(validation), "correct")
```

All three bands are correct in this small example. The first week's winning probability is only 0.540. Inspect its other two probabilities and explain how a model can choose the correct band while assigning substantial probability to alternatives.

**Step 248 · Why do the thresholds stay still on the first update?** Start with all output weights at zero. Every class sends zero gradient back through its connection to each hidden unit. The output weights can still learn, which opens a gradient path on the second update.

```python
row = train[3]
thresholds = (0.5, 1.0)
first_weights, first_thresholds = joint_step(initial, thresholds, row, rate=0.01)
assert first_weights != initial and first_thresholds == thresholds
_, second_thresholds = joint_step(first_weights, first_thresholds, row, rate=0.01)
assert second_thresholds != thresholds
```

**Step 249 · Can an active unit receive zero gradient?** Give the first hidden feature the same weight in every class. Changing that feature adds the same amount to all three logits. Softmax preserves the probabilities, so the three gradient contributions cancel.

```python
shared = [[bias, 2.0, late] for bias, early, late in example_weights]
early_grad, late_grad = feature_gradient(shared, example_inputs, 2)
assert example_inputs[1] > 0
assert isclose(early_grad, 0.0, abs_tol=1e-12)
assert abs(late_grad) > 1e-6
```

**Step 250 · Does an update help a different score band?** Train once on week 4, then measure the change in loss for each training week. Shared parameters let one example affect predictions for others. Look for a positive change and a negative change.

```python
changes = []
for h, n, score in train:
    y = target(score)
    before = cross_entropy(logits(example_weights, features(h, n)), y)
    after = cross_entropy(logits(updated_weights, features(h, n, updated_thresholds)), y)
    changes.append(after - before)
print([round(delta, 4) for delta in changes])
assert min(changes) < 0 < max(changes)
```

**Step 251 · Does swapping two training weeks change the result?** Use the same two examples and learning rate in both orders. The second gradient is evaluated at the parameters produced by the first example. Inspect the resulting probabilities for week 4.

```python
def two_week_prediction(rows):
    w, t = example_weights, (0.5, 1.0)
    for row in rows:
        w, t = joint_step(w, t, row, rate=0.1)
    return softmax(logits(w, features(5, 18, t)))

forward = two_week_prediction([train[1], train[3]])
reverse = two_week_prediction([train[3], train[1]])
print(forward, reverse)
assert abs(forward[2] - reverse[2]) > 1e-6
```

**Step 252 · How many training weeks activate each unit?** A learned threshold can cross a training example's activity level. Count how many weeks supply each hidden unit with a positive activation before and after repeated updates.

```python
def coverage(thresholds):
    rows = [features(h, n, thresholds) for h, n, _ in train]
    return [sum(row[j] > 0 for row in rows) for j in (1, 2)]

w, t = example_weights, (0.5, 1.0)
print("Initial coverage:", coverage(t))
for epoch in range(30):
    for row in train:
        w, t = joint_step(w, t, row, rate=0.05)
print("Learned thresholds and coverage:", t, coverage(t))
```

**Step 253 · Do moving thresholds improve held-out loss?** Start both models from the same weights. Match the example order, learning rate and update count. Freeze the thresholds in one run, then compare mean cross-entropy on three held-out weeks.

```python
def compare_thresholds(learn):
    w, t = example_weights, (0.5, 1.0)
    for epoch in range(30):
        for row in train:
            w, next_t = joint_step(w, t, row, rate=0.05)
            if learn:
                t = next_t
    held_out = [(3, 11, 66), (5, 20, 82), (2, 9, 60)]
    losses = [cross_entropy(logits(w, features(h, n, t)), target(s))
              for h, n, s in held_out]
    return sum(losses) / len(losses)

print("Frozen and learned:", compare_thresholds(False), compare_thresholds(True))
```

## Lesson 29 · Probability calibration and scoring rules (steps 254–264)

Run `python3 lessons/29_quiz_calibration.py` from the repository root. This lesson uses only the Python standard library to inspect how well a classifier's stated probabilities match observed outcomes.

**Step 254 · Group confidences into fixed-width bins.** `calibration_bins` partitions probabilities in `[0, 1]` into equal intervals and records each bin's count, mean confidence and empirical accuracy. Confidence `1.0` maps to the final bin instead of overflowing past `num_bins - 1`.

**Step 255 · Expected calibration error (ECE).** `expected_calibration_error` weights each nonempty bin's `|accuracy - confidence|` gap by its fraction of examples. A perfectly matched set of bins gives `0.0`, while systematic overconfidence raises the average gap.

**Step 256 · Worst-case gap with MCE.** `max_calibration_error` takes the largest `|accuracy - confidence|` across nonempty bins. When eight well-calibrated predictions sit beside two overconfident misses, ECE stays `0.19` while MCE flags the `0.95` gap.

**Step 257 · Multiclass Brier score.** `multiclass_brier_score` sums squared differences between predicted probabilities and the one-hot label vector, ranging from `0.0` (perfect certainty on the true class) to `2.0` (certainty on a wrong class).

**Step 258 · Baseline Brier comparison.** Predicting uniform probabilities `(1/3, 1/3, 1/3)` across three quiz bands yields a Brier score of `2/3`. Matching the empirical class frequencies lowers the baseline without using any input features.

**Step 259 · Temperature scaling.** `temperature_softmax` divides each logit by `T > 0` before applying stable softmax. Temperatures below `1` sharpen the distribution toward the largest logit, while values above `1` soften confidence.

**Step 260 · Prediction entropy.** `entropy` measures spread in nats, from `0` for a certain prediction to `log(K)` for uniform guessing across `K` classes. Increasing temperature raises entropy monotonically on distinct logits.

**Step 261 · Preserving argmax under scaling.** Because dividing every logit by a positive `T` is strictly order-preserving, temperature scaling recalibrates confidence without changing any predicted quiz band or classification accuracy.

**Step 262 · Fit temperature on held-out logits.** `fit_temperature` searches candidate values of `T` to minimize mean cross-entropy on a separate calibration split, softening overconfident misses without touching the training weights.

**Step 263 · Label smoothing.** `smooth_target` reserves a small mass `alpha` evenly across all classes. On an already confident prediction, `smoothed_cross_entropy` keeps a positive floor loss so training does not push logits toward infinity.

**Step 264 · Confidence-based abstention.** `evaluate_with_abstention` accepts predictions only when the top probability meets `min_confidence`. Raising the threshold lowers coverage but filters out ambiguous quiz-band rows where errors cluster.
