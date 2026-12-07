# Kaggle Remote Experiment Workflow

Use the Kaggle CLI runner in `kaggle_runner/` (`yaseenarafathridit/prac-experiment-runner`) to run GPU experiments remotely while developing locally:

1. **Edit locally**: Make and verify code changes in the local repository.
2. **Git commit & push**: Commit changes and push the active branch (e.g., `feature/prac-25d`) to GitHub so the remote Kaggle kernel clones the latest code.
3. **Push to Kaggle**:
   ```bash
   kaggle kernels push -p kaggle_runner/
   ```
4. **Poll status**:
   ```bash
   kaggle kernels status yaseenarafathridit/prac-experiment-runner
   ```
   Wait until the kernel status reports `complete` (or check for `error`).
5. **Download results**:
   ```bash
   kaggle kernels output yaseenarafathridit/prac-experiment-runner -p ./kaggle_outputs
   ```
   Downloaded artifacts in `kaggle_outputs/` are gitignored and should not be committed.
