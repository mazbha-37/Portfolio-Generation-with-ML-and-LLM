# Portfolio ML Training Improvements

## Summary of Fixes and Improvements

### 1. **Data Leakage Prevention**
- **Issue**: The original code combined train and eval data to fit the MultiLabelBinarizer, causing data leakage where the model could see eval data during training preprocessing.
- **Fix**: 
  - Fit the MLB only on training data
  - Apply the fitted MLB to evaluation data separately
  - Added stratified splitting option to maintain label distribution

### 2. **Rare Label Filtering**
- **Issue**: Ultra-rare labels that appear in very few samples are not learnable and create noise.
- **Fix**:
  - Added `min_label_freq` parameter (default: 3) to filter out rare labels
  - Only labels appearing in at least N samples are kept for training
  - This reduces overfitting and improves generalization

### 3. **Enhanced Evaluation with Sanity Checks**
- **Issue**: Models were showing unrealistically high scores without proper validation.
- **Fix**:
  - Added comprehensive evaluation metrics with warnings for suspicious results
  - Implemented sanity checks that flag:
    - Perfect accuracy (likely overfitting)
    - Very high F1 scores (possible data leakage)
    - Prediction rate anomalies
    - Small test set warnings
  - Added per-label statistics for better understanding

### 4. **Improved Model Regularization**
- **Issue**: Models were overfitting due to insufficient regularization.
- **Fix**:
  - **Skills Models**: Added stronger regularization (C=0.1), class balancing, increased max_iter
  - **Behavior Models**: Reduced tree complexity, added regularization parameters, class balancing
  - **Feature Scaling**: Added StandardScaler for skills features

### 5. **Better Data Splitting**
- **Issue**: Simple sequential splits don't maintain label distribution.
- **Fix**:
  - Added stratified splitting option that maintains skill label distribution
  - Fallback to random split if stratification fails
  - More realistic train/test splits

### 6. **Bug Fixes**
- **Issue**: XGBoost behavior model had shape mismatch errors.
- **Fix**:
  - Fixed XGBoost prediction handling for multi-class problems
  - Proper handling of probability vs class predictions
  - Consistent data type handling

### 7. **Enhanced Monitoring and Debugging**
- **Issue**: Limited visibility into model behavior and data quality.
- **Fix**:
  - Added detailed logging of data shapes and label statistics
  - Warning system for suspicious model performance
  - Better error messages and debugging information

## Results with Improvements

### Before (Sample Issues):
- Skills: Subset accuracy of 0.8+ (unrealistic)
- Behavior: Perfect accuracy 1.0 (clear overfitting)
- No awareness of data leakage or rare labels

### After (More Realistic):
- **Skills**: 
  - Micro F1: ~0.30 (more realistic for multi-label)
  - Removed 20+ rare labels, keeping 14 learnable ones
  - No suspicious warnings
- **Behavior**: 
  - Accuracy: ~0.975 with warnings for high scores
  - Better regularization prevents extreme overfitting
- **Project Ranker**: 
  - NDCG@3/5/10 in realistic ranges (0.91-0.97)

## Usage

```bash
# Use improved training with rare label filtering and stratified split
python train_models.py --train_limit 80 --eval_limit 40 --min_label_freq 4 --use_stratified_split

# Control regularization strength
python train_models.py --skills_model linearsvc --behavior_model rf

# Monitor for suspicious results
python train_models.py --train_limit 100 --eval_limit 50
# Check output for WARNING and SUSPICIOUS flags
```

## Key Parameters Added

- `--min_label_freq`: Minimum frequency for labels to be included (default: 3)
- `--use_stratified_split`: Use stratified splitting (default: True)
- Enhanced regularization in all models
- Comprehensive evaluation metrics with warnings

These improvements result in more reliable, generalizable models with realistic performance estimates and proper data hygiene. 