# Evaluation Report

## Stage 1 (Tumor vs No Tumor)
- Accuracy: 0.9506
- Precision: 0.9667
- Recall: 0.9641
- F1 Score: 0.9654
- Label Map: {0: 'no_tumor', 1: 'tumor'}

### Confusion Matrix (Table)
| | Pred 0 | Pred 1 |
|---|---:|---:|
| True 0 | 275 | 25 |
| True 1 | 27 | 726 |

### Confusion Matrix (Plot)
_Install matplotlib to generate confusion matrix plots._

### ROC Curve (Stage 1)
_Install matplotlib to generate ROC curve plot._

### Precision-Recall Curve (Stage 1)
_Install matplotlib to generate PR curve plot._

## Stage 2 (Tumor Type)
- Accuracy: 0.9920
- Macro Precision: 0.9921
- Macro Recall: 0.9920
- Macro F1 Score: 0.9921
- Label Map: {0: 'glioma', 1: 'meningioma', 2: 'pituitary'}

### Confusion Matrix (Table)
| | Pred 0 | Pred 1 | Pred 2 |
|---|---:|---:|---:|
| True 0 | 244 | 0 | 1 |
| True 1 | 1 | 244 | 2 |
| True 2 | 0 | 2 | 259 |

### Confusion Matrix (Plot)
_Install matplotlib to generate confusion matrix plots._

### Classification Report
```
              precision    recall  f1-score   support

           0       1.00      1.00      1.00       245
           1       0.99      0.99      0.99       247
           2       0.99      0.99      0.99       261

    accuracy                           0.99       753
   macro avg       0.99      0.99      0.99       753
weighted avg       0.99      0.99      0.99       753

```

### ROC Curves (Stage 2)
_Install matplotlib to generate stage 2 ROC curves._

### Precision-Recall Curves (Stage 2)
_Install matplotlib to generate stage 2 PR curves._
