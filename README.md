# MedQA Assistant

## GenAI - Lab 04

University Kasdi Merbah Ouargla

- Daoui Mouhmed Abdessamed
- Omari Mouhmed
- Group 1

## 1. Project Overview

MedQA Assistant is a biomedical question-answering
application based on reinforcement learning.

The model receives a scientific research context
and a question, then predicts one of three answers:
Yes, No, or Maybe.

## 2. Technologies

- Python
- PyTorch
- Hugging Face Transformers
- TRL
- PEFT / LoRA
- GRPO
- Streamlit
- Google Colab

## 3. Dataset

We used the PubMedQA labeled dataset containing
1000 samples.

- Training set: 800 samples
- Validation set: 100 samples
- Test set: 100 samples

## 4. Model Configuration

- Base model: Qwen2.5-0.5B-Instruct
- Training algorithm: GRPO
- Fine-tuning method: LoRA
- Learning rate: 0.0001
- Temperature: 1.2
- Training steps: 50
- Number of generations: 4
- LoRA rank: 16
- Reward: 1 for correct answers, 0 otherwise
- Training GPU: Tesla T4

## 5. Experimental Results

| Experiment | Validation Accuracy | Macro F1 |
|---|---:|---:|
| Baseline | 12% | 0.0786 |
| Experiment 1 | 53% | 0.3731 |
| Experiment 2 | 55% | 0.2366 |
| Experiment 3 | 55% | 0.2381 |
| Experiment 4 | 55% | 0.2397 |
| Final Model | 55% | 0.2366 |

Experiment 1 was selected based on its highest
validation Macro F1 score.

The final model was retrained using the selected
configuration, but the results differed slightly.

## 6. Final Test Results

- Test samples: 100
- Correct predictions: 55
- Incorrect predictions: 45
- Test accuracy: 55%
- Macro F1: 0.2543

Validation accuracy improved from 12% to 55%,
an increase of 43 percentage points.

## 7. Training Visualization

### Accuracy Comparison

![Accuracy](results/accuracy_comparison.png)

### Reward Curves

![Rewards](results/reward_comparison.png)

## 8. Published Model

Hugging Face:

https://huggingface.co/Mouhmed23/PubMedQA-Qwen-GRPO

The repository contains the trained LoRA adapter
and tokenizer files.

## 9. How to Run the Application

Python 3.13 is recommended.

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

The model is downloaded during the first prediction.

## 10. Project Structure

- app.py: Streamlit application
- training.ipynb: Training and evaluation notebook
- requirements.txt: Application dependencies
- results/: Experimental results and visualizations

Some result files were recovered from saved notebook
outputs after the Colab runtime expired. The original
full prediction CSV and detailed training logs
were not recovered.

## 11. Limitations

- The model is biased toward the Yes class.
- It fails to predict Maybe correctly on the test set.
- It does not outperform the majority-class accuracy.
- It may generate invalid answers.
- Repeated training can produce different results.

## 12. Conclusion

This project demonstrates how GRPO and LoRA can be
used to fine-tune a language model for biomedical
question answering and integrate it into a web app.

The results show improvement over the original
model, but further work is needed to address
class imbalance and improve reliability.

This project is for educational purposes only.
It must not be used for medical advice or
clinical decisions.
## 13. Application Demo

The following video demonstrates the MedQA Assistant
running locally and generating an answer using
the trained model.

[Watch the Demo Video](./MedQA_Demo.mp4)
## 14. Prediction Examples

The following examples were obtained from the
final model evaluation on the test set.

| Example (Question Topic) | Ground Truth | Prediction | Reward | Result |
|---|---|---|---:|---|
| Non-invasive diagnosis of esophageal varices | yes | yes | 1 | Correct |
| Necessity of ureteral meatus dilatation | no | no | 1 | Correct |
| Myocardial oxygenation and energy metabolism | no | yes | 0 | Incorrect |
| Prognostic information from HER2 immunoreactivity | maybe | yes | 0 | Incorrect |
| Lethal outcome of autoerotic asphyxiation | yes | lethal | 0 | Incorrect |

The model answered two of these five examples
correctly. The failures illustrate its bias
toward the Yes class and its occasional generation
of answers outside the expected labels.

[View full prediction examples](./results/five_examples.csv)
