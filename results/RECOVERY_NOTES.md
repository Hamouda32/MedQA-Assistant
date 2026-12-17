# Recovery notes

Source: saved outputs in the submitted Lab 04 notebook. No model training or inference was run during recovery.

- The six PNG files are the original embedded notebook plots (display versions, not necessarily byte-identical to the lost savefig files).
- `experiment_log.csv` and `final_summary.csv` were reconstructed from displayed tables. Macro F1 and mean reward are rounded to four decimals as displayed. Learning rates for experiments 3 and 4 are restored to 0.00005 using their source configurations, because the display rounded them to 0.0000.
- `five_examples.csv` contains all five original printed examples, in their original order.
- `prediction_distribution.csv` contains printed distributions only (plus the printed ground-truth distributions). Final validation prediction distribution was not printed and is omitted.
- `training_loss_displayed.csv` contains 250 displayed training-loss values, rounded to six decimals, not the original raw logs.
- `evaluation_outputs.txt` preserves printed evaluation and training summaries.
- The original `final_test_results.csv` with all 100 question-level predictions and the full JSON trainer histories cannot be recovered from the saved outputs alone. They are not fabricated here. Reward curves are available as images, not exact per-step numeric histories.
- Experiment 1 was selected by validation macro F1 (0.3731). The final retraining achieved validation macro F1 0.2366 and test macro F1 0.2543; test accuracy 55%, equal to the majority-class baseline. This is educational only, not for clinical use.
